# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# THE KERNEL BODIES OF SEQUENTIAL'S LAYER equilibrium (autograd/nn_equilibrium.mojo): the root z of z - tanh(W z + x + b), a line of the input a
# thread, by Newton's method with the step halved until the residual falls, and the system of its gradient, (I - D W)' v = g with D = 1 - z z.
# 64-bit inside; every sum ascending from +0. Shared by HostExec and DeviceExec through sequence/dispatch.mojo.
# Codes OP_EQL_FIRST .. OP_EQL_LAST (7870 .. 7879).
#
# A line's words (equilibrium_words): z (n), the residual (n), the step (n), the trial (n), the matrix (n, n)
from sequence.ops import FP, Args
from core.d64_words import D64, D64_HALF, D64_INF, D64_ONE, D64_TWO, D64_ZERO, dabs, dadd, ddiv, dexp, dfrom_f32, disnan, dle, dlt, dmul, dneg, dsub, dto_f32
from optimize.simplex_body import VW

comptime OP_EQL_SOLVE = 7870   # (lines)
comptime OP_EQL_COUNT = 7871   # (1) how many lines did not settle
comptime OP_EQL_PULL = 7872    # (lines) the gradient in the argument of tanh
comptime OP_EQL_BACK_W = 7873  # (n n)
comptime OP_EQL_BACK_B = 7874  # (n)
comptime OP_EQL_FIRST = 7870
comptime OP_EQL_LAST = 7879

#: the most times a step is halved
comptime _HALVINGS = 30


@always_inline
def equilibrium_words(n: Int) -> Int:
    """The 64-bit words of one line."""
    return n * n + 4 * n


@always_inline
def _words(p: FP, at: Int) -> VW:
    """The 64-bit words from word `at` of a buffer that begins on one (an executor's every buffer does)."""
    return VW(p.unsafe_bitcast[UInt64]().unsafe_offset(at).unsafe_origin_cast[MutAnyOrigin]())


@always_inline
def _tanh(u: D64) -> D64:
    """1 - 2 / (exp(2 u) + 1): right to a 64-bit rounding of 1, which is what the residual is measured in."""
    return dsub(D64_ONE, ddiv(D64_TWO, dadd(dexp(dadd(u, u)), D64_ONE)))


@always_inline
def _system_cell(a: Args, i: Int, j: Int, bent: D64) -> D64:
    """Entry (i, j) of I - D W, `bent` = -D_i: the one matrix of Newton's step and, turned, of the gradient."""
    var cell = dmul(bent, dfrom_f32(a.p0.unsafe_load(i * a.i0 + j)))
    return dadd(cell, D64_ONE) if i == j else cell


@always_inline
def _residual(a: Args, x: Int, z: VW, f: VW, J: VW) -> D64:
    """z - tanh(W z + x + b) into f and its matrix I - D W into J; its largest size, infinite where a number is lost. `x`: the line's first number."""
    var n = a.i0
    var most = D64_ZERO
    var lost = False
    for i in range(n):  # native data loop (over the layer's width)
        var u = dadd(dfrom_f32(a.p1.unsafe_load(x + i)), dfrom_f32(a.p2.unsafe_load(i)))
        for j in range(n):  # native data loop (over the width)
            u = dadd(u, dmul(dfrom_f32(a.p0.unsafe_load(i * n + j)), z[j]))
        var h = _tanh(u)
        var bent = dsub(dmul(h, h), D64_ONE)  # -D
        for j in range(n):  # native data loop (as above)
            J[i * n + j] = _system_cell(a, i, j, bent)
        var off = dsub(z[i], h)
        f[i] = off
        var size = dabs(off)
        lost = lost or disnan(size)
        if dlt(most, size):
            most = size
    return D64_INF if lost else most


@always_inline
def _eliminate(J: VW, r: VW, n: Int):
    """r of J y = r becomes y: elimination with the largest pivot of each column, the first of equal ones. J is used up. A matrix without an
    inverse leaves infinities or NaN."""
    for k in range(n):  # native data loop (over the columns)
        var at = k
        var best = dabs(J[k * n + k])
        for i in range(k + 1, n):  # native data loop (over the rows below)
            var size = dabs(J[i * n + k])
            if dlt(best, size):
                best = size
                at = i
        if at != k:
            for j in range(k, n):  # native data loop (over the rest of the two rows)
                var held = J[k * n + j]
                J[k * n + j] = J[at * n + j]
                J[at * n + j] = held
            var other = r[k]
            r[k] = r[at]
            r[at] = other
        for i in range(k + 1, n):  # native data loop (over the rows below)
            var part = dneg(ddiv(J[i * n + k], J[k * n + k]))
            for j in range(k + 1, n):  # native data loop (over the rest of the row)
                J[i * n + j] = dadd(J[i * n + j], dmul(part, J[k * n + j]))
            r[i] = dadd(r[i], dmul(part, r[k]))
    for back in range(n):  # native data loop (over the rows, from the last)
        var i = n - 1 - back
        var acc = r[i]
        for j in range(i + 1, n):  # native data loop (over the numbers found)
            acc = dsub(acc, dmul(J[i * n + j], r[j]))
        r[i] = ddiv(acc, J[i * n + i])


@always_inline
def _solve(t: Int, a: Args):
    """Line t's root from z = 0, and whether it settled."""
    var n = a.i0
    var z = _words(a.p3, t * equilibrium_words(n))
    var f = z.words_from(n)
    var d = z.words_from(2 * n)
    var trial = z.words_from(3 * n)
    var J = z.words_from(4 * n)
    var x = t * n
    var tol = dfrom_f32(a.f0)
    for i in range(n):  # native data loop (over the width)
        z[i] = D64_ZERO
    var most = _residual(a, x, z, f, J)
    for _ in range(a.i1):  # native data loop (over Newton's iterations)
        if dle(most, tol) or not dlt(most, D64_INF):
            break
        for i in range(n):  # native data loop (over the width)
            d[i] = f[i]
        _eliminate(J, d, n)
        var step = D64_ONE
        var fell = False
        for _ in range(_HALVINGS):  # native data loop (over the halvings)
            for i in range(n):  # native data loop (over the width)
                trial[i] = dsub(z[i], dmul(step, d[i]))
            var next = _residual(a, x, trial, f, J)
            if dlt(next, most):
                most = next
                fell = True
                break
            step = dmul(step, D64_HALF)
        if not fell:
            break
        for i in range(n):  # native data loop (over the width)
            z[i] = trial[i]
    for i in range(n):  # native data loop (over the width)
        a.p4.unsafe_store(x + i, dto_f32(z[i]))
    a.p5.unsafe_store(t, Float32(0) if dle(most, tol) else Float32(1))


@always_inline
def _pull(t: Int, a: Args):
    """Line t's gradient in the argument of tanh: D v, (I - D W)' v = the gradient in z."""
    var n = a.i0
    var v = _words(a.p3, t * equilibrium_words(n))
    var J = v.words_from(4 * n)
    var x = t * n
    for i in range(n):  # native data loop (over the width)
        v[i] = dfrom_f32(a.p2.unsafe_load(x + i))
        var z = dfrom_f32(a.p1.unsafe_load(x + i))
        var bent = dsub(dmul(z, z), D64_ONE)  # -D
        for j in range(n):  # native data loop (over the width)
            J[j * n + i] = _system_cell(a, i, j, bent)
    _eliminate(J, v, n)
    for i in range(n):  # native data loop (over the width)
        var z = dfrom_f32(a.p1.unsafe_load(x + i))
        var moved = dto_f32(dmul(dsub(D64_ONE, dmul(z, z)), v[i]))
        a.p4.unsafe_store(x + i, moved)
        a.p5.unsafe_store(x + i, moved)


@always_inline
def apply_nn_equilibrium[OP: Int](t: Int, a: Args):
    """Item t (the table above)."""
    comptime if OP == OP_EQL_SOLVE:
        # p0 W, p1 x, p2 b, p3 the words, p4 z, p5 1 for a line that did not settle; i0 n, i1 the most iterations; f0 the tolerance
        _solve(t, a)
    elif OP == OP_EQL_COUNT:
        # p0 the lines' marks, p1 their sum; i1 lines
        var acc = D64_ZERO
        for k in range(a.i1):  # native data loop (over the lines)
            acc = dadd(acc, dfrom_f32(a.p0.unsafe_load(k)))
        a.p1.unsafe_store(t, dto_f32(acc))
    elif OP == OP_EQL_PULL:
        # p0 W, p1 z, p2 the gradient in z, p3 the words, p4 the answer, p5 the gradient in x, the same numbers; i0 n
        _pull(t, a)
    elif OP == OP_EQL_BACK_W:
        # p0 the gradient in the argument, p1 z, p2 the gradient in W; i0 n, i1 lines
        var i = t // a.i0
        var j = t - i * a.i0
        var acc = D64_ZERO
        for k in range(a.i1):  # native data loop (over the lines)
            acc = dadd(acc, dmul(dfrom_f32(a.p0.unsafe_load(k * a.i0 + i)), dfrom_f32(a.p1.unsafe_load(k * a.i0 + j))))
        a.p2.unsafe_store(t, dto_f32(acc))
    elif OP == OP_EQL_BACK_B:
        # p0 the gradient in the argument, p2 the gradient in b; i0 n, i1 lines
        var acc = D64_ZERO
        for k in range(a.i1):  # native data loop (over the lines)
            acc = dadd(acc, dfrom_f32(a.p0.unsafe_load(k * a.i0 + t)))
        a.p2.unsafe_store(t, dto_f32(acc))


@always_inline
def nn_equilibrium_weight[OP: Int](a: Args) -> Int:
    """About the additions of one item: what sizes the host's tasks. No word depends on it."""
    comptime if OP == OP_EQL_SOLVE or OP == OP_EQL_PULL:
        var n = max(a.i0, 1)
        return 4 * n * n * (n + 8)
    else:
        return 4 * max(a.i1, 1)
