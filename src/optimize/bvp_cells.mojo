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

float64 words (core/d64_words.mojo); the programs float32 (usermodel/eval.mojo). No allocation, no module state.

THE WORDS: the first BVH_LEN words of the column hold the sizes and the places of the parts (integers, BVH_*); a node's
values stand together (node q's from q n on). A block is n rows of W = 2 n + k words: the left node's columns, the right
one's, the parameters'. An eliminated pair is its 2 n x n reflections and triangle, n factors, and its n x W first
rows. The core is its W x W factors, W exchanges, W row scales, W words of work and whether it is singular."""
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_TWO, D64_HALF, D64_NAN, dabs, dadd, ddiv, deq, dfrom_f32, dfrom_int, dgt, dlt, dmul,
    dneg, dsqrt, dsub,
)
from core.special_d64 import sd_round_f32
from optimize.linalg_body import PF
from optimize.quad_words import QUAD_RUN, QuadArgs
from usermodel.eval import um_forward, um_jacobian_column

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
comptime BV_TURN = 40      # one node's values between the caller's rows and a node's words
comptime BV_SPLINE = 41    # one interval's coefficients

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
    return w + Int(w[field])


@always_inline
def _dot_row(m: _W, x: _W, n: Int) -> D64:
    var s = D64_ZERO
    for j in range(n):  # the row
        s = dadd(s, dmul(m[j], x[j]))
    return s


# ---------------------------------------------------------------- the residuals


@always_inline
def _rows(u: Int, a: QuadArgs, w: _W):
    """BV_ROWS. i1 the points' x, i2 their y, i3 p, i4 the inputs (1 + n + k words a point)."""
    var n = Int(w[BVH_N])
    var k = Int(w[BVH_K])
    var dst = w + (a.i4 + u * (1 + n + k))
    dst[0] = w[a.i1 + u]
    for e in range(n):  # the values
        dst[1 + e] = w[a.i2 + u * n + e]
    for e in range(k):  # the parameters
        dst[1 + n + e] = w[a.i3 + e]


@always_inline
def _rhs(u: Int, a: QuadArgs, w: _W):
    """BV_RHS. i1 the points' x and i4 its stride, i2 their y and i5 its stride, i3 their f: f + S y / (x - a), or D f at
    x = a."""
    var n = Int(w[BVH_N])
    var start = _at(w, BVH_NUMBERS)[BVN_A]
    var x = w[a.i1 + u * a.i4]
    var f = w + (a.i3 + u * n)
    if deq(x, start):
        var kept = _at(w, BVH_WORK)
        for e in range(n):  # the values
            kept[e] = f[e]
        var d = _at(w, BVH_D)
        for e in range(n):  # the values
            f[e] = _dot_row(d + e * n, kept, n)
        return
    var s = _at(w, BVH_S)
    for e in range(n):  # the values
        f[e] = dadd(f[e], ddiv(_dot_row(s + e * n, w + (a.i2 + u * a.i5), n), dsub(x, start)))


@always_inline
def _middle(u: Int, a: QuadArgs, w: _W):
    """BV_MIDDLE. i2 the nodes' y."""
    var n = Int(w[BVH_N])
    var h = _at(w, BVH_H)[u]
    var y = w + (a.i2 + u * n)
    var f = _at(w, BVH_F) + u * n
    var dst = _at(w, BVH_YM) + u * n
    for e in range(n):  # the values
        dst[e] = dsub(dmul(D64_HALF, dadd(y[n + e], y[e])), dmul(dmul(_EIGHTH, h), dsub(f[n + e], f[e])))


@always_inline
def _residual(u: Int, a: QuadArgs, w: _W):
    """BV_RESIDUAL. i2 the nodes' y."""
    var n = Int(w[BVH_N])
    var h = ddiv(_at(w, BVH_H)[u], _SIX)
    var y = w + (a.i2 + u * n)
    var f = _at(w, BVH_F) + u * n
    var fm = _at(w, BVH_FM) + u * n
    var dst = _at(w, BVH_R) + u * n
    for e in range(n):  # the values
        dst[e] = dsub(dsub(y[n + e], y[e]), dmul(h, dadd(dadd(f[e], f[n + e]), dmul(_FOUR, fm[e]))))


@always_inline
def _ends(a: QuadArgs, w: _W):
    """BV_ENDS. i2 the nodes' y, i3 p, i4 the inputs: y(a), y(b), p."""
    var n = Int(w[BVH_N])
    var last = a.i2 + (Int(w[BVH_M]) - 1) * n
    for e in range(n):  # the values
        w[a.i4 + e] = w[a.i2 + e]
        w[a.i4 + n + e] = w[last + e]
    for e in range(Int(w[BVH_K])):  # the parameters
        w[a.i4 + 2 * n + e] = w[a.i3 + e]


# ---------------------------------------------------------------- the Jacobian


@always_inline
def _jacobian(u: Int, a: QuadArgs, plan: PF, w: _W, scr: PF):
    """BV_JAC. i1 the inputs (i3 words a point), i2 the Jacobians, i4 the inputs left out at the front, i5 the outputs,
    i6 a forward pass's words, i9 the plan's place: d output e / d input i4 + c at [e][c], exact derivatives of the
    program, a tangent pass a column."""
    var pl = plan + a.i9
    var src = w + (a.i1 + u * a.i3)
    for e in range(a.i3):  # the program's inputs: its first scratch words, in order
        scr[e] = sd_round_f32(src[e])
    um_forward(pl, scr)
    var width = a.i3 - a.i4
    var dst = w + (a.i2 + u * a.i5 * width)
    var tan = scr + a.i6
    var col = tan + a.i6
    for c in range(width):  # the columns
        um_jacobian_column(pl, scr, tan, a.i4 + c, col)
        for e in range(a.i5):  # the outputs
            dst[e * width + c] = dfrom_f32(col[e])


@always_inline
def _jacobian_rhs(u: Int, a: QuadArgs, w: _W):
    """BV_JAC_RHS. i1 the points' x, i2 their Jacobians: + S / (x - a) in y's columns, or D times all at x = a."""
    var n = Int(w[BVH_N])
    var width = n + Int(w[BVH_K])
    var start = _at(w, BVH_NUMBERS)[BVN_A]
    var x = w[a.i1 + u]
    var g = w + (a.i2 + u * n * width)
    if deq(x, start):
        var kept = _at(w, BVH_WORK)
        for e in range(n * width):  # the Jacobian
            kept[e] = g[e]
        var d = _at(w, BVH_D)
        for e in range(n):  # the rows
            for c in range(width):  # the columns
                var s = D64_ZERO
                for j in range(n):  # the row of D
                    s = dadd(s, dmul(d[e * n + j], kept[j * width + c]))
                g[e * width + c] = s
        return
    var s = _at(w, BVH_S)
    for e in range(n):  # the rows
        for c in range(n):  # y's columns
            g[e * width + c] = dadd(g[e * width + c], ddiv(s[e * n + c], dsub(x, start)))


@always_inline
def _block(u: Int, a: QuadArgs, w: _W):
    """BV_BLOCK. i1 the nodes' Jacobians, i2 the middles', i3 the blocks. scipy's `construct_global_jac`."""
    var n = Int(w[BVH_N])
    var k = Int(w[BVH_K])
    var width = n + k
    var h = _at(w, BVH_H)[u]
    var h6 = ddiv(h, _SIX)
    var h12 = ddiv(dmul(h, h), _TWELVE)
    var g0 = w + (a.i1 + u * n * width)
    var g1 = g0 + n * width
    var gm = w + (a.i2 + u * n * width)
    var dst = w + (a.i3 + u * bvp_block_words(n, k))
    var cols = 2 * n + k
    for e in range(n):  # the rows
        var own = dst + e * cols
        for c in range(n):  # the nodes' columns
            var t0 = D64_ZERO
            var t1 = D64_ZERO
            for j in range(n):  # the middle's row
                t0 = dadd(t0, dmul(gm[e * width + j], g0[j * width + c]))
                t1 = dadd(t1, dmul(gm[e * width + j], g1[j * width + c]))
            var one = D64_ONE if e == c else D64_ZERO
            var twice = dmul(D64_TWO, gm[e * width + c])
            own[c] = dsub(dsub(dneg(one), dmul(h6, dadd(g0[e * width + c], twice))), dmul(h12, t0))
            own[n + c] = dadd(dsub(one, dmul(h6, dadd(g1[e * width + c], twice))), dmul(h12, t1))
        for c in range(n, width):  # the parameters' columns
            var t = D64_ZERO
            for j in range(n):  # the middle's row
                t = dadd(t, dmul(gm[e * width + j], dsub(g0[j * width + c], g1[j * width + c])))
            var middle = dadd(gm[e * width + c], dmul(dmul(_EIGHTH, h), t))
            own[n + c] = dneg(dmul(h6, dadd(dadd(g0[e * width + c], g1[e * width + c]), dmul(_FOUR, middle))))


# ---------------------------------------------------------------- the linear system


@always_inline
def _factor(u: Int, a: QuadArgs, w: _W):
    """BV_FACTOR. i1 a level's blocks, i2 the next level's, i3 the level's count, i4 its pairs. A last block without a
    neighbour goes on as it is."""
    var n = Int(w[BVH_N])
    var k = Int(w[BVH_K])
    var cols = 2 * n + k
    var size = bvp_block_words(n, k)
    var first = w + (a.i1 + 2 * u * size)
    var low = w + (a.i2 + u * size)
    if 2 * u + 1 >= a.i3:
        for e in range(size):  # the block
            low[e] = first[e]
        return
    var second = first + size
    var q = w + (a.i4 + u * bvp_pair_words(n, k))
    var tau = q + 2 * n * n
    var top = tau + n
    for r in range(n):  # the rows
        for c in range(n):  # the columns of the node between, then of the outer ones
            q[r * n + c] = first[r * cols + n + c]
            q[(n + r) * n + c] = second[r * cols + c]
            top[r * cols + c] = first[r * cols + c]
            top[r * cols + n + c] = D64_ZERO
            low[r * cols + c] = D64_ZERO
            low[r * cols + n + c] = second[r * cols + n + c]
        for c in range(2 * n, cols):  # the parameters' columns
            top[r * cols + c] = first[r * cols + c]
            low[r * cols + c] = second[r * cols + c]
    var broken = False
    for c in range(n):  # the reflections
        var x0 = q[c * n + c]
        var rest = D64_ZERO
        for r in range(c + 1, 2 * n):  # the column below the diagonal
            rest = dadd(rest, dmul(q[r * n + c], q[r * n + c]))
        tau[c] = D64_ZERO
        if rest == D64_ZERO:
            broken = broken or deq(x0, D64_ZERO)
            continue
        var beta = dsqrt(dadd(dmul(x0, x0), rest))
        if dgt(x0, D64_ZERO):
            beta = dneg(beta)
        var scale = ddiv(D64_ONE, dsub(x0, beta))
        var t = ddiv(dsub(beta, x0), beta)
        for r in range(c + 1, 2 * n):  # the reflection's vector
            q[r * n + c] = dmul(q[r * n + c], scale)
        q[c * n + c] = beta
        tau[c] = t
        for j in range(c + 1, n):  # the node's other columns
            var s = q[c * n + j]
            for r in range(c + 1, 2 * n):  # the rows
                s = dadd(s, dmul(q[r * n + c], q[r * n + j]))
            s = dmul(s, t)
            q[c * n + j] = dsub(q[c * n + j], s)
            for r in range(c + 1, 2 * n):  # the rows
                q[r * n + j] = dsub(q[r * n + j], dmul(q[r * n + c], s))
        for j in range(cols):  # the outer columns
            _reflect(q, c, t, n, top + j, low + j, cols)
    if broken:  # the node between is not determined: the last system is told by a NaN
        for e in range(size):  # the block
            low[e] = D64_NAN


@always_inline
def _reflect(q: _W, c: Int, t: D64, n: Int, top: _W, low: _W, stride: Int):
    """Reflection c on one column whose first n entries stand at `top`, the others at `low`, `stride` words apart."""
    var s = top[c * stride]
    for r in range(c + 1, n):  # the first rows
        s = dadd(s, dmul(q[r * n + c], top[r * stride]))
    for r in range(n):  # the others
        s = dadd(s, dmul(q[(n + r) * n + c], low[r * stride]))
    s = dmul(s, t)
    top[c * stride] = dsub(top[c * stride], s)
    for r in range(c + 1, n):  # the first rows
        top[r * stride] = dsub(top[r * stride], dmul(q[r * n + c], s))
    for r in range(n):  # the others
        low[r * stride] = dsub(low[r * stride], dmul(q[(n + r) * n + c], s))


@always_inline
def _forward(u: Int, a: QuadArgs, w: _W):
    """BV_FORWARD. i1 a level's right-hand sides (n words a block), i2 the next level's, i3 the level's count, i4 its
    pairs, i5 the pairs' own n words."""
    var n = Int(w[BVH_N])
    var first = w + (a.i1 + 2 * u * n)
    var low = w + (a.i2 + u * n)
    if 2 * u + 1 >= a.i3:
        for e in range(n):  # the block's
            low[e] = first[e]
        return
    var q = w + (a.i4 + u * bvp_pair_words(n, Int(w[BVH_K])))
    var tau = q + 2 * n * n
    var top = w + (a.i5 + u * n)
    for e in range(n):  # the two blocks'
        top[e] = first[e]
        low[e] = first[n + e]
    for c in range(n):  # the reflections
        if tau[c] != D64_ZERO:
            _reflect(q, c, tau[c], n, top, low, 1)


@always_inline
def _core(a: QuadArgs, w: _W):
    """BV_CORE. i1 the last block, i2 the boundary conditions' Jacobian (n + k rows), i3 the core. Rows scaled to a
    largest entry of 1, partial pivoting."""
    var n = Int(w[BVH_N])
    var k = Int(w[BVH_K])
    var size = 2 * n + k
    var m = w + a.i3
    var swaps = m + size * size
    var scales = swaps + size
    var flag = scales + 2 * size
    flag[0] = UInt64(0)
    for r in range(size):  # the rows
        var src = w + (a.i1 + r * size) if r < n else w + (a.i2 + (r - n) * size)
        var most = D64_ZERO
        for c in range(size):  # the columns
            if not dlt(dabs(src[c]), most):
                most = dabs(src[c])
        var scale = ddiv(D64_ONE, most) if dgt(most, D64_ZERO) else D64_ZERO
        scales[r] = scale
        for c in range(size):  # the columns
            m[r * size + c] = dmul(src[c], scale)
    for c in range(size):  # the pivots
        var best = c
        for r in range(c + 1, size):  # the rows below
            if dgt(dabs(m[r * size + c]), dabs(m[best * size + c])):
                best = r
        swaps[c] = UInt64(best)
        if not dgt(dabs(m[best * size + c]), _TINY_PIVOT):  # (a NaN too)
            flag[0] = UInt64(1)
            return
        if best != c:
            for j in range(size):  # the row
                var held = m[c * size + j]
                m[c * size + j] = m[best * size + j]
                m[best * size + j] = held
        for r in range(c + 1, size):  # the rows below
            var l = ddiv(m[r * size + c], m[c * size + c])
            m[r * size + c] = l
            for j in range(c + 1, size):  # the row
                m[r * size + j] = dsub(m[r * size + j], dmul(l, m[c * size + j]))


@always_inline
def _core_solve(a: QuadArgs, w: _W):
    """BV_CORE_SOLVE. i1 the last block's right-hand side, i2 the boundary conditions' residual, i3 the core, i4 the
    step (a node's n words each, then p's)."""
    var n = Int(w[BVH_N])
    var k = Int(w[BVH_K])
    var size = 2 * n + k
    var m = w + a.i3
    var swaps = m + size * size
    var scales = swaps + size
    var b = scales + size
    for r in range(size):  # the rows
        b[r] = dmul(w[a.i1 + r] if r < n else w[a.i2 + r - n], scales[r])
    for c in range(size):  # the exchanges, as they were made
        var best = Int(swaps[c])
        var held = b[c]
        b[c] = b[best]
        b[best] = held
    for r in range(size):  # forward
        for j in range(r):  # the row
            b[r] = dsub(b[r], dmul(m[r * size + j], b[j]))
    var r = size - 1
    while r >= 0:  # backward
        for j in range(r + 1, size):  # the row
            b[r] = dsub(b[r], dmul(m[r * size + j], b[j]))
        b[r] = ddiv(b[r], m[r * size + r])
        r -= 1
    var nodes = Int(w[BVH_M])
    for e in range(n):  # the outer nodes
        w[a.i4 + e] = b[e]
        w[a.i4 + (nodes - 1) * n + e] = b[n + e]
    for e in range(k):  # the parameters
        w[a.i4 + nodes * n + e] = b[2 * n + e]


@always_inline
def _back(u: Int, a: QuadArgs, w: _W):
    """BV_BACK. i1 the intervals a block of the level spans, i3 the level's count, i4 its pairs, i5 their right-hand
    sides, i6 the step."""
    if 2 * u + 1 >= a.i3:
        return
    var n = Int(w[BVH_N])
    var k = Int(w[BVH_K])
    var cols = 2 * n + k
    var nodes = Int(w[BVH_M])
    var q = w + (a.i4 + u * bvp_pair_words(n, k))
    var top = q + 2 * n * n + n
    var b = w + (a.i5 + u * n)
    var v = w + a.i6
    var left = v + 2 * u * a.i1 * n
    var right = v + min((2 * u + 2) * a.i1, nodes - 1) * n
    var own = v + (2 * u + 1) * a.i1 * n
    var p = v + nodes * n
    var r = n - 1
    while r >= 0:  # the rows, last first
        var s = b[r]
        for c in range(n):  # the outer nodes' columns
            s = dsub(s, dmul(top[r * cols + c], left[c]))
            s = dsub(s, dmul(top[r * cols + n + c], right[c]))
        for c in range(k):  # the parameters' columns
            s = dsub(s, dmul(top[r * cols + 2 * n + c], p[c]))
        for c in range(r + 1, n):  # the triangle's row
            s = dsub(s, dmul(q[r * n + c], own[c]))
        own[r] = ddiv(s, q[r * n + r])
        r -= 1


# ---------------------------------------------------------------- Newton's step


@always_inline
def _trial(u: Int, a: QuadArgs, w: _W):
    """BV_TRIAL. i1 y, i2 p, i3 the step, i4 the new y, i5 the new p. Unit m is p's."""
    var n = Int(w[BVH_N])
    var nodes = Int(w[BVH_M])
    var alpha = _at(w, BVH_NUMBERS)[BVN_ALPHA]
    if u == nodes:
        for e in range(Int(w[BVH_K])):  # the parameters
            w[a.i5 + e] = dsub(w[a.i2 + e], dmul(alpha, w[a.i3 + nodes * n + e]))
        return
    var at = u * n
    if u == 0 and w[BVH_SINGULAR] != UInt64(0):  # S y(a) = 0
        var kept = _at(w, BVH_WORK)
        for e in range(n):  # the values
            kept[e] = dsub(w[a.i1 + e], dmul(alpha, w[a.i3 + e]))
        for e in range(n):  # the values
            w[a.i4 + e] = _dot_row(_at(w, BVH_B) + e * n, kept, n)
        return
    for e in range(n):  # the values
        w[a.i4 + at + e] = dsub(w[a.i1 + at + e], dmul(alpha, w[a.i3 + at + e]))


@always_inline
def _cost(u: Int, a: QuadArgs, w: _W):
    """BV_COST. i1 the step, i2 its words, i3 the runs' sums."""
    var s = D64_ZERO
    for e in range(u * QUAD_RUN, min((u + 1) * QUAD_RUN, a.i2)):  # the run, ascending
        s = dadd(s, dmul(w[a.i1 + e], w[a.i1 + e]))
    w[a.i3 + u] = s


@always_inline
def _unmet(u: Int, a: QuadArgs, w: _W):
    """BV_UNMET. i1 the residuals' count n (m - 1), i3 the runs' counts (float64). scipy's Newton test
    |r| < (2 / 3) h 0.05 tol (1 + |f|)."""
    var n = Int(w[BVH_N])
    var r = _at(w, BVH_R)
    var f = _at(w, BVH_FM)
    var h = _at(w, BVH_H)
    var part = ddiv(_at(w, BVH_NUMBERS)[BVN_TOL], dfrom_int(30))  # 2 / 3 x 0.05
    var count = 0
    for e in range(u * QUAD_RUN, min((u + 1) * QUAD_RUN, a.i1)):  # the run
        if not dlt(dabs(r[e]), dmul(dmul(part, h[e // n]), dadd(D64_ONE, dabs(f[e])))):
            count += 1
    w[a.i3 + u] = dfrom_int(count)


# ---------------------------------------------------------------- the spline and the mesh


@always_inline
def _coefficient(w: _W, y: _W, i: Int, e: Int, which: Int) -> D64:
    """scipy's `create_spline`: the coefficient of (x - x_i)^(3 - which) of value e on interval i."""
    var n = Int(w[BVH_N])
    var f = _at(w, BVH_F)
    if which == 3:
        return y[i * n + e]
    var f0 = f[i * n + e]
    if which == 2:
        return f0
    var h = _at(w, BVH_H)[i]
    var slope = ddiv(dsub(y[(i + 1) * n + e], y[i * n + e]), h)
    var t = ddiv(dsub(dadd(f0, f[(i + 1) * n + e]), dmul(D64_TWO, slope)), h)
    if which == 0:
        return ddiv(t, h)
    return dsub(ddiv(dsub(slope, f0), h), t)


@always_inline
def _spline_at(w: _W, y: _W, i: Int, e: Int, z: D64) -> D64:
    var v = _coefficient(w, y, i, e, 0)
    for which in range(1, 4):  # Horner's steps
        v = dadd(dmul(v, z), _coefficient(w, y, i, e, which))
    return v


@always_inline
def _points(u: Int, a: QuadArgs, w: _W):
    """BV_POINTS. i2 y, i3 p, i4 the program's inputs, i5 the slopes. Unit 2 i + side: x_i + h (1 +- sqrt(3 / 7)) / 2."""
    var n = Int(w[BVH_N])
    var k = Int(w[BVH_K])
    var i = u // 2
    var y = w + a.i2
    var h = dmul(D64_HALF, _at(w, BVH_H)[i])
    var part = dmul(h, _at(w, BVH_NUMBERS)[BVN_LOBATTO])
    var z = dadd(h, part) if u == 2 * i else dsub(h, part)
    var dst = w + (a.i4 + u * (1 + n + k))
    var slopes = w + (a.i5 + u * n)
    dst[0] = dadd(_at(w, BVH_X)[i], z)
    for e in range(n):  # the values
        dst[1 + e] = _spline_at(w, y, i, e, z)
        var c0 = dmul(dfrom_int(3), _coefficient(w, y, i, e, 0))
        var c1 = dmul(D64_TWO, _coefficient(w, y, i, e, 1))
        slopes[e] = dadd(dmul(dadd(dmul(c0, z), c1), z), _coefficient(w, y, i, e, 2))
    for e in range(k):  # the parameters
        dst[1 + n + e] = w[a.i3 + e]


@always_inline
def _rms(u: Int, a: QuadArgs, w: _W):
    """BV_RMS. i1 f at the Lobatto points, i2 the spline's slopes there, i3 the answers. scipy's
    `estimate_rms_residuals`: the 5 point Lobatto rule of the squared relative residual, 0 at the nodes."""
    var n = Int(w[BVH_N])
    var h = _at(w, BVH_H)[u]
    var r = _at(w, BVH_R) + u * n
    var fm = _at(w, BVH_FM) + u * n
    var middle = D64_ZERO
    var outer = D64_ZERO
    for e in range(n):  # the values
        var v = ddiv(ddiv(dmul(dmul(dfrom_int(3), D64_HALF), r[e]), h), dadd(D64_ONE, dabs(fm[e])))
        middle = dadd(middle, dmul(v, v))
        for side in range(2):  # the two points
            var at = (2 * u + side) * n + e
            var f = w[a.i1 + at]
            var o = ddiv(dsub(w[a.i2 + at], f), dadd(D64_ONE, dabs(f)))
            outer = dadd(outer, dmul(o, o))
    var s = dadd(ddiv(dmul(dfrom_int(32), middle), dfrom_int(45)), ddiv(dmul(dfrom_int(49), outer), dfrom_int(90)))
    w[a.i3 + u] = dsqrt(dmul(D64_HALF, s))


@always_inline
def _mesh(u: Int, a: QuadArgs, w: _W):
    """BV_MESH. i1 the new nodes' intervals of the old mesh (integers), i2 their distances from its left ends, i3 y,
    i4 the answers."""
    var n = Int(w[BVH_N])
    var i = Int(w[a.i1 + u])
    for e in range(n):  # the values
        w[a.i4 + u * n + e] = _spline_at(w, w + a.i3, i, e, w[a.i2 + u])


@always_inline
def _turn(u: Int, a: QuadArgs, w: _W):
    """BV_TURN. i1 the source, i2 the destination, i3 the nodes, i4 1: from the caller's rows (a value's nodes together)
    to a node's words, 0: back."""
    var n = Int(w[BVH_N])
    for e in range(n):  # the values
        if a.i4 != 0:
            w[a.i2 + u * n + e] = w[a.i1 + e * a.i3 + u]
        else:
            w[a.i2 + e * a.i3 + u] = w[a.i1 + u * n + e]


@always_inline
def _spline(u: Int, a: QuadArgs, w: _W):
    """BV_SPLINE. i2 y, i3 the coefficients, (4, m - 1, n)."""
    var n = Int(w[BVH_N])
    var count = Int(w[BVH_M]) - 1
    for which in range(4):  # the powers, the third first
        for e in range(n):  # the values
            w[a.i3 + (which * count + u) * n + e] = _coefficient(w, w + a.i2, u, e, which)


@always_inline
def bvp_cell[CELL: Int](u: Int, a: QuadArgs, plan: PF, w: _W, scr: PF):
    """Unit u of the launch CELL (BV_*)."""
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
        _jacobian(u, a, plan, w, scr)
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
    elif CELL == BV_TURN:
        _turn(u, a, w)
    else:  # BV_SPLINE
        _spline(u, a, w)
