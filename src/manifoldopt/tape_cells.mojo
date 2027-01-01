# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE INTERPRETER OF A MANIFOLD'S TAPES (manifoldopt/words.mojo MI_*): one thread runs a range of matrix instructions over its own registers,
in binary64 words. Every matrix body stands here once, whatever the manifold and the operation.

DUAL: the tangent of every register (MH_WIDE words behind it) is carried along, so one run gives the derivative of a whole operation along
one direction of its arguments. The tangents of the factorizations are the exact ones, never the derivative of an iteration (the one tape that
is an iteration itself, the Stiefel logarithm, has a derivative that settles with it):
  Q of A = Q R      Z = dA R^-1, M = Q' Z; dQ = Z + Q N, N the upper triangle of -(M + M'), half its diagonal
  f(A), A = V L V'  V (G * (V' dA V)) V', G the divided differences of f at the eigenvalues (Daleckii and Krein): equal eigenvalues are
                    no exception
  A^-1 B            A^-1 (dB - dA X)
  S X + X S = B     the same equation for dB - dS X - X dS
  exp(A)            the scaled series and its squarings, each differentiated (their count is a constant)
  A = U S V'        dv_j = sum_i c_ij v_i, c_ij = (A v_i . dA v_j + dA v_i . A v_j) / (s_j^2 - s_i^2), ds_j = u_j . dA v_j,
                    du_j = (dA v_j + sum_i c_ij A v_i - u_j ds_j) / s_j: singular values that are equal have none, and it is not finite

One thread; the caller's words only; no allocation, no state."""
from cholesky.chol_cell import chol_backward_d64, chol_factor_d64, chol_forward_d64
from core.d64_words import (
    D64, D64_HALF, D64_NAN, D64_ONE, D64_ZERO, dabs, dadd, ddiv, dfrom_int, dgt, dlt, dmax, dmul, dneg, dsqrt, dsub,
)
from manifoldopt.small import sm_divided, sm_function, sm_slope
from manifoldopt.small_factors import sm_columns, sm_eigen, sm_qr
from manifoldopt.words import (
    MH_INS, MH_WIDE, MI_DET, MI_DIAG, MI_DOTS, MI_EXPM, MI_EYE, MI_FILL, MI_GAPS, MI_HAD, MI_LIN, MI_LYAP, MI_MAP, MI_NARROW, MI_PROD, MI_PUT,
    MI_QR, MI_SOLVE, MI_SPREAD, MI_SVD, MI_SYM, MI_SYMF, MI_TURN, MI_WIDER, MI_WORDS, PI, PW, mo,
)
from manifoldopt.words import MI_PASS, MO_SHOTS_END

comptime _TERMS = 14


@always_inline
def _product[ADD: Bool](w: PW, dst: Int, a: Int, b: Int, r: Int, k: Int, c: Int, flips: Int):
    """dst (r x c) = op(a) op(b) (ADD: added to it), op by `flips` as MI_PROD's f."""
    var ar = k
    var ak = 1
    if flips & 1 != 0:
        ar = 1
        ak = r
    var bk = c
    var bc = 1
    if flips & 2 != 0:
        bk = 1
        bc = k
    for i in range(r):  # small-loop(one small matrix)
        for j in range(c):
            var total = D64_ZERO
            for t in range(k):
                total = dadd(total, dmul(w[unsafe_offset=a + i * ar + t * ak], w[unsafe_offset=b + t * bk + j * bc]))
            var at = dst + i * c + j
            comptime if ADD:
                total = dadd(w[unsafe_offset=at], total)
            w[unsafe_offset=at] = total


@always_inline
def _dot(w: PW, a: Int, b: Int, step: Int, count: Int) -> D64:
    var total = D64_ZERO
    for i in range(count):  # small-loop(one column of a small matrix)
        total = dadd(total, dmul(w[unsafe_offset=a + i * step], w[unsafe_offset=b + i * step]))
    return total


@always_inline
def _symmetric(w: PW, dst: Int, a: Int, n: Int, skew: Bool):
    for i in range(n):  # small-loop(one small matrix)
        for j in range(n):
            var x = w[unsafe_offset=a + i * n + j]
            var y = w[unsafe_offset=a + j * n + i]
            w[unsafe_offset=dst + i * n + j] = dmul(D64_HALF, dsub(x, y) if skew else dadd(x, y))


@always_inline
def _qr[DUAL: Bool](w: PW, h: Int, dst: Int, a: Int, b: Int, r: Int, n: Int):
    sm_qr(w, a, dst, b, r, n)
    comptime if DUAL:
        var z = dst + h
        for j in range(n):  # small-loop(the columns)
            for i in range(r):  # small-loop(the rows)
                var left = w[unsafe_offset=a + h + i * n + j]
                for t in range(j):  # small-loop(the columns before)
                    left = dsub(left, dmul(w[unsafe_offset=z + i * n + t], w[unsafe_offset=b + t * n + j]))
                w[unsafe_offset=z + i * n + j] = ddiv(left, w[unsafe_offset=b + j * n + j])
        var m = b + n * n
        _product[False](w, m, dst, z, n, r, n, 1)
        for i in range(r):  # small-loop(the rows)
            for j in range(n):  # small-loop(the columns)
                var total = w[unsafe_offset=z + i * n + j]
                for t in range(j + 1):  # small-loop(N's column)
                    var part = w[unsafe_offset=m + t * n + j]
                    if t < j:
                        part = dadd(part, w[unsafe_offset=m + j * n + t])
                    total = dsub(total, dmul(w[unsafe_offset=dst + i * n + t], part))
                w[unsafe_offset=z + i * n + j] = total


@always_inline
def _of_symmetric[DUAL: Bool](w: PW, h: Int, dst: Int, a: Int, b: Int, n: Int, which: Int, held: Bool):
    """MI_SYMF. The workspace: the matrix and then its eigenvalues, the eigenvectors, two products, the function at each eigenvalue. `held`:
    the first two stand there, left by the instruction before."""
    var v = b + n * n
    var f = b + 4 * n * n
    if not held:
        _symmetric(w, b, a, n, False)
        sm_eigen(w, b, v, n)
    for i in range(n):  # small-loop(the eigenvalues)
        w[unsafe_offset=f + i] = sm_function(which, w[unsafe_offset=b + i * n + i])
    var weighed = v + n * n  # (row i of V times the function, once for every j)
    for i in range(n):  # small-loop(one small matrix, both triangles by the same products)
        for t in range(n):
            w[unsafe_offset=weighed + t] = dmul(w[unsafe_offset=v + i * n + t], w[unsafe_offset=f + t])
        for j in range(i + 1):
            var total = D64_ZERO
            for t in range(n):
                total = dadd(total, dmul(w[unsafe_offset=weighed + t], w[unsafe_offset=v + j * n + t]))
            w[unsafe_offset=dst + i * n + j] = total
            w[unsafe_offset=dst + j * n + i] = total
    comptime if DUAL:
        var one = v + n * n
        var two = one + n * n
        _symmetric(w, dst + h, a + h, n, False)
        _product[False](w, one, dst + h, v, n, n, n, 0)
        _product[False](w, two, v, one, n, n, n, 1)
        for i in range(n):  # small-loop(one small matrix)
            for j in range(n):
                var gap = sm_divided(which, w[unsafe_offset=b + i * n + i], w[unsafe_offset=b + j * n + j], w[unsafe_offset=f + i],
                                     w[unsafe_offset=f + j])
                w[unsafe_offset=two + i * n + j] = dmul(gap, w[unsafe_offset=two + i * n + j])
        _product[False](w, one, v, two, n, n, n, 0)
        _product[False](w, dst + h, one, v, n, n, n, 2)


@always_inline
def _lyapunov(w: PW, dst: Int, b: Int, held: Int, n: Int):
    """X of S X + X S = B from S's eigenvalues (held) and eigenvectors (behind them); two products of workspace after those."""
    var v = held + n * n
    var one = v + n * n
    var two = one + n * n
    _product[False](w, one, b, v, n, n, n, 0)
    _product[False](w, two, v, one, n, n, n, 1)
    for i in range(n):  # small-loop(one small matrix)
        for j in range(n):
            w[unsafe_offset=two + i * n + j] = ddiv(w[unsafe_offset=two + i * n + j],
                                                    dadd(w[unsafe_offset=held + i * n + i], w[unsafe_offset=held + j * n + j]))
    _product[False](w, one, v, two, n, n, n, 0)
    _product[False](w, dst, one, v, n, n, n, 2)


@always_inline
def _less_products(w: PW, h: Int, rest: Int, b: Int, a: Int, x: Int, n: Int, c: Int, both: Bool):
    """rest = dB - dA X, and with `both` less X dA too: what the tangent of a solve is a solve of."""
    for i in range(n):  # small-loop(one small matrix)
        for j in range(c):
            var total = w[unsafe_offset=b + h + i * c + j]
            for t in range(n):
                total = dsub(total, dmul(w[unsafe_offset=a + h + i * n + t], w[unsafe_offset=x + t * c + j]))
            if both:
                for t in range(n):
                    total = dsub(total, dmul(w[unsafe_offset=x + i * n + t], w[unsafe_offset=a + h + t * n + j]))
            w[unsafe_offset=rest + i * c + j] = total


@always_inline
def _solve[DUAL: Bool](w: PW, h: Int, dst: Int, a: Int, b: Int, held: Int, n: Int, c: Int):
    """MI_SOLVE; not numbers where a is not positive definite."""
    var fails = chol_factor_d64(w, a, held, n) != 0
    for turn in range(2 if DUAL else 1):  # small-loop(the value, then its tangent)
        var at = dst
        var src = b
        if turn == 1:
            at = dst + h
            src = at
            _less_products(w, h, at, b, a, dst, n, c, False)
        if fails:
            for i in range(n * c):  # small-loop(one small matrix)
                w[unsafe_offset=at + i] = D64_NAN
            continue
        for j in range(c):  # small-loop(the right sides)
            chol_forward_d64(w, held, n, w, src + j, c, at + j, c)
            chol_backward_d64(w, held, n, w, at + j, c, at + j, c)


@always_inline
def _exponential[DUAL: Bool](w: PW, h: Int, dst: Int, a: Int, b: Int, n: Int):
    """exp(a): a over 2^s with its largest row sum at most 1/2, fourteen terms (the next is under 2^-54 of the sum), s squarings."""
    var norm = D64_ZERO
    for i in range(n):  # small-loop(one small matrix)
        var row = D64_ZERO
        for j in range(n):
            row = dadd(row, dabs(w[unsafe_offset=a + i * n + j]))
        norm = dmax(norm, row)
    var squarings = 0
    var share = D64_ONE
    while dgt(norm, D64_HALF) and squarings < 64:  # small-loop(the halvings)
        norm = dmul(norm, D64_HALF)
        share = dmul(share, D64_HALF)
        squarings += 1
    var next = b + n * n
    for turn in range(2 if DUAL else 1):  # small-loop(the value, then its tangent)
        var side = turn * h
        for i in range(n * n):  # small-loop(one small matrix)
            w[unsafe_offset=b + side + i] = dmul(share, w[unsafe_offset=a + side + i])
            w[unsafe_offset=dst + side + i] = D64_ZERO
    for i in range(n):  # small-loop(the diagonal)
        w[unsafe_offset=dst + i * n + i] = D64_ONE
    for step in range(_TERMS + squarings):  # small-loop(the terms, the last first, then the squarings)
        var series = step < _TERMS
        var left = b if series else dst
        _product[False](w, next, left, dst, n, n, n, 0)
        comptime if DUAL:
            _product[False](w, next + h, left + h, dst, n, n, n, 0)
            _product[True](w, next + h, left, dst + h, n, n, n, 0)
        var below = dfrom_int(_TERMS - step) if series else D64_ONE
        for turn in range(2 if DUAL else 1):  # small-loop(the value, then its tangent)
            var side = turn * h
            for i in range(n * n):  # small-loop(one small matrix)
                w[unsafe_offset=dst + side + i] = ddiv(w[unsafe_offset=next + side + i], below)
        if series:
            for i in range(n):  # small-loop(the diagonal)
                w[unsafe_offset=dst + i * n + i] = dadd(D64_ONE, w[unsafe_offset=dst + i * n + i])


@always_inline
def svd_words(r: Int, c: Int, k: Int) -> Int:
    """The words behind MI_SVD's b."""
    return k + c * k + 2 * r * c + c * c + 2 * c


@always_inline
def _singular[DUAL: Bool](w: PW, h: Int, dst: Int, a: Int, b: Int, r: Int, c: Int, k: Int):
    """MI_SVD: the k largest singular values and their vectors, by one-sided Jacobi."""
    var v = b + k
    var own = v + c * k          # A times the rotations
    var turned = own + r * c     # the rotations
    var squares = turned + c * c
    var place = squares + c
    var moved = place + c        # dA times the rotations
    for i in range(r * c):  # small-loop(one small matrix)
        w[unsafe_offset=own + i] = w[unsafe_offset=a + i]
    sm_columns(w, own, turned, r, c)
    for j in range(c):  # small-loop(the columns)
        w[unsafe_offset=squares + j] = _dot(w, own + j, own + j, c, r)
        w[unsafe_offset=place + j] = UInt64(0)
    comptime if DUAL:
        _product[False](w, moved, a + h, turned, r, c, c, 0)
    for j in range(k):  # small-loop(the values asked, the largest first)
        var top = -1
        for i in range(c):  # small-loop(the columns not taken)
            if w[unsafe_offset=place + i] == UInt64(0) and (top < 0 or dgt(w[unsafe_offset=squares + i], w[unsafe_offset=squares + top])):
                top = i
        w[unsafe_offset=place + top] = UInt64(1)
        var square = w[unsafe_offset=squares + top]
        var s = dsqrt(square)
        w[unsafe_offset=b + j] = s
        for i in range(r):  # small-loop(the rows)
            w[unsafe_offset=dst + i * k + j] = ddiv(w[unsafe_offset=own + i * c + top], s)
        for i in range(c):  # small-loop(the rows)
            w[unsafe_offset=v + i * k + j] = w[unsafe_offset=turned + i * c + top]
        comptime if DUAL:
            var ds = ddiv(_dot(w, own + top, moved + top, c, r), s)
            w[unsafe_offset=b + h + j] = ds
            for i in range(r):  # small-loop(the rows)
                w[unsafe_offset=dst + h + i * k + j] = w[unsafe_offset=moved + i * c + top]
            for i in range(c):  # small-loop(the rows)
                w[unsafe_offset=v + h + i * k + j] = D64_ZERO
            for t in range(c):  # small-loop(the other columns)
                if t == top:
                    continue
                var share = ddiv(dadd(_dot(w, own + t, moved + top, c, r), _dot(w, moved + t, own + top, c, r)),
                                 dsub(square, w[unsafe_offset=squares + t]))
                for i in range(r):  # small-loop(the rows)
                    var at = dst + h + i * k + j
                    w[unsafe_offset=at] = dadd(w[unsafe_offset=at], dmul(share, w[unsafe_offset=own + i * c + t]))
                for i in range(c):  # small-loop(the rows)
                    var at = v + h + i * k + j
                    w[unsafe_offset=at] = dadd(w[unsafe_offset=at], dmul(share, w[unsafe_offset=turned + i * c + t]))
            for i in range(r):  # small-loop(the rows)
                var at = dst + h + i * k + j
                w[unsafe_offset=at] = ddiv(dsub(w[unsafe_offset=at], dmul(w[unsafe_offset=dst + i * k + j], ds)), s)


@always_inline
def _below_zero(w: PW, a: Int, b: Int, n: Int) -> Bool:
    """Whether the determinant of the n x n matrix at w[a] is below 0, by elimination with row exchanges in w[b]."""
    for i in range(n * n):  # small-loop(one small matrix)
        w[unsafe_offset=b + i] = w[unsafe_offset=a + i]
    var below = False
    for j in range(n):  # small-loop(the columns)
        var pivot = j
        for i in range(j + 1, n):  # small-loop(the rows below)
            if dgt(dabs(w[unsafe_offset=b + i * n + j]), dabs(w[unsafe_offset=b + pivot * n + j])):
                pivot = i
        if pivot != j:
            below = not below
            for t in range(n):  # small-loop(two rows)
                var x = w[unsafe_offset=b + j * n + t]
                w[unsafe_offset=b + j * n + t] = w[unsafe_offset=b + pivot * n + t]
                w[unsafe_offset=b + pivot * n + t] = x
        var own = w[unsafe_offset=b + j * n + j]
        if dlt(own, D64_ZERO):
            below = not below
        for i in range(j + 1, n):  # small-loop(the rows below)
            var share = ddiv(w[unsafe_offset=b + i * n + j], own)
            for t in range(j, n):
                var at = b + i * n + t
                w[unsafe_offset=at] = dsub(w[unsafe_offset=at], dmul(share, w[unsafe_offset=b + j * n + t]))
    return below


@always_inline
def _linear(w: PW, num: PW, op: Int, dst: Int, a: Int, r: Int, k: Int, c: Int, f: Int, flip: Bool, tangent: Bool):
    """The instructions that are linear in a, for the value or for its tangent (whose constants are 0)."""
    if op == MI_SYM:
        _symmetric(w, dst, a, r, f == 1)
    elif op == MI_PUT:
        for i in range(r):  # small-loop(a block)
            for j in range(c):
                w[unsafe_offset=dst + i * k + j] = w[unsafe_offset=a + i * f + j]
    elif op == MI_TURN:
        for i in range(r):  # small-loop(one small matrix)
            for j in range(c):
                w[unsafe_offset=dst + j * r + i] = w[unsafe_offset=a + i * c + j]
    elif op == MI_DET:
        for i in range(r):  # small-loop(one small matrix)
            for j in range(r):
                var src = 1 - j if flip and j < 2 else j
                w[unsafe_offset=dst + i * r + j] = w[unsafe_offset=a + i * r + src]
    elif op == MI_WIDER:
        for i in range(r):  # small-loop(one small matrix)
            for j in range(r):
                var re = w[unsafe_offset=a + 2 * (i * r + j)]
                var im = w[unsafe_offset=a + 2 * (i * r + j) + 1]
                var at = dst + 2 * i * 2 * r + 2 * j
                w[unsafe_offset=at] = re
                w[unsafe_offset=at + 1] = dneg(im)
                w[unsafe_offset=at + 2 * r] = im
                w[unsafe_offset=at + 2 * r + 1] = re
    elif op == MI_NARROW:
        for i in range(r):  # small-loop(one small matrix)
            for j in range(r):
                var at = a + 2 * i * 2 * r + 2 * j
                w[unsafe_offset=dst + 2 * (i * r + j)] = dmul(D64_HALF, dadd(w[unsafe_offset=at], w[unsafe_offset=at + 2 * r + 1]))
                w[unsafe_offset=dst + 2 * (i * r + j) + 1] = dmul(D64_HALF, dsub(w[unsafe_offset=at + 2 * r], w[unsafe_offset=at + 1]))
    elif op == MI_DIAG:
        for i in range(r):  # small-loop(one small matrix)
            for j in range(r):
                w[unsafe_offset=dst + i * r + j] = w[unsafe_offset=a + i] if i == j else D64_ZERO
    elif op == MI_EYE:
        for i in range(r):  # small-loop(one small matrix)
            for j in range(r):
                var x = w[unsafe_offset=a + i * r + j] if a >= 0 else D64_ZERO
                if i == j and not tangent:
                    x = dadd(x, num[unsafe_offset=f])
                w[unsafe_offset=dst + i * r + j] = x
    else:  # MI_FILL
        for i in range(r):  # small-loop(a register)
            w[unsafe_offset=dst + i] = D64_ZERO if tangent else num[unsafe_offset=f]


@always_inline
def _elementwise[DUAL: Bool](w: PW, num: PW, h: Int, op: Int, dst: Int, a: Int, b: Int, r: Int, k: Int, f: Int):
    """MI_LIN, MI_HAD, MI_MAP, MI_DOTS and MI_SPREAD. dst may be a or b of the first three."""
    if op == MI_LIN:
        var plain = num[unsafe_offset=f]
        var factor = dmul(plain, w[unsafe_offset=k]) if k >= 0 else plain
        var bend = D64_ZERO
        comptime if DUAL:
            if k >= 0:
                bend = dmul(plain, w[unsafe_offset=k + h])
        for i in range(r):  # small-loop(a register)
            var y = w[unsafe_offset=b + i]
            comptime if DUAL:
                var step = dmul(factor, w[unsafe_offset=b + h + i])
                if k >= 0:
                    step = dadd(step, dmul(bend, y))
                w[unsafe_offset=dst + h + i] = dadd(w[unsafe_offset=a + h + i], step) if a >= 0 else step
            var moved = dmul(factor, y)
            w[unsafe_offset=dst + i] = dadd(w[unsafe_offset=a + i], moved) if a >= 0 else moved
        return
    if op == MI_HAD:
        for i in range(r):  # small-loop(a register)
            var x = w[unsafe_offset=a + i]
            var y = w[unsafe_offset=b + i]
            var made = ddiv(x, y) if f == 1 else dmul(x, y)
            comptime if DUAL:
                var dx = w[unsafe_offset=a + h + i]
                var dy = w[unsafe_offset=b + h + i]
                w[unsafe_offset=dst + h + i] = ddiv(dsub(dx, dmul(made, dy)), y) if f == 1 else dadd(dmul(dx, y), dmul(x, dy))
            w[unsafe_offset=dst + i] = made
        return
    if op == MI_MAP:
        for i in range(r):  # small-loop(a register)
            var x = w[unsafe_offset=a + i]
            var y = sm_function(f, x)
            comptime if DUAL:
                w[unsafe_offset=dst + h + i] = dmul(sm_slope(f, x, y), w[unsafe_offset=a + h + i])
            w[unsafe_offset=dst + i] = y
        return
    for g in range(r):  # small-loop(the groups: rows, or columns)
        var from_g = g if f == 1 else g * k
        var step = r if f == 1 else 1
        if op == MI_DOTS:
            w[unsafe_offset=dst + g] = _dot(w, a + from_g, b + from_g, step, k)
            comptime if DUAL:
                w[unsafe_offset=dst + h + g] = dadd(_dot(w, a + h + from_g, b + from_g, step, k), _dot(w, a + from_g, b + h + from_g, step, k))
        else:
            var s = w[unsafe_offset=b + g]
            for t in range(k):
                var at = from_g + t * step
                var x = w[unsafe_offset=a + at]
                comptime if DUAL:
                    w[unsafe_offset=dst + h + at] = dadd(dmul(w[unsafe_offset=a + h + at], s), dmul(x, w[unsafe_offset=b + h + g]))
                w[unsafe_offset=dst + at] = dmul(x, s)


@always_inline
def mo_run[DUAL: Bool](spec: PI, num: PW, w: PW, first: Int, count: Int):
    """Instructions first .. first + count - 1 over the registers w (module note)."""
    var h = mo(spec, MH_WIDE)
    var runs = first  # MO_SHOTS_END: the next instruction that is run
    for s in range(first, first + count):  # small-loop(the tape, in order: each instruction reads earlier ones)
        comptime if MO_SHOTS_END:
            if s < runs:
                continue
        var at = MH_INS + s * MI_WORDS
        var op = mo(spec, at)
        var dst = mo(spec, at + 1)
        var a = mo(spec, at + 2)
        var b = mo(spec, at + 3)
        var r = mo(spec, at + 4)
        var k = mo(spec, at + 5)
        var c = mo(spec, at + 6)
        var f = mo(spec, at + 7)
        comptime if MO_SHOTS_END:
            if op == MI_PASS:
                if dlt(w[unsafe_offset=a], num[unsafe_offset=f]):
                    runs = s + 1 + k
                continue
        if op == MI_PROD:
            _product[False](w, dst, a, b, r, k, c, f)
            comptime if DUAL:
                _product[False](w, dst + h, a + h, b, r, k, c, f)
                _product[True](w, dst + h, a, b + h, r, k, c, f)
        elif op == MI_LIN or op == MI_HAD or op == MI_MAP or op == MI_DOTS or op == MI_SPREAD:
            _elementwise[DUAL](w, num, h, op, dst, a, b, r, k, f)
        elif op == MI_QR:
            _qr[DUAL](w, h, dst, a, b, r, c)
        elif op == MI_SYMF:
            _of_symmetric[DUAL](w, h, dst, a, b, r, f, k != 0)
        elif op == MI_SOLVE:
            _solve[DUAL](w, h, dst, a, b, k, r, c)
        elif op == MI_LYAP:
            _symmetric(w, k, a, r, False)
            sm_eigen(w, k, k + r * r, r)
            _lyapunov(w, dst, b, k, r)
            comptime if DUAL:
                _less_products(w, h, k + h, b, a, dst, r, r, True)
                _lyapunov(w, dst + h, k + h, k, r)
        elif op == MI_EXPM:
            _exponential[DUAL](w, h, dst, a, b, r)
        elif op == MI_SVD:
            _singular[DUAL](w, h, dst, a, b, r, c, k)
        elif op == MI_GAPS:
            for i in range(r):  # small-loop(one small matrix)
                for j in range(r):
                    var made = D64_ZERO
                    var slope = D64_ZERO
                    if i != j:
                        var x = w[unsafe_offset=a + i]
                        var y = w[unsafe_offset=a + j]
                        made = ddiv(D64_ONE, dsub(dmul(y, y), dmul(x, x)))
                        comptime if DUAL:
                            var dx = dmul(x, w[unsafe_offset=a + h + i])
                            var dy = dmul(y, w[unsafe_offset=a + h + j])
                            slope = dneg(dmul(dmul(made, made), dadd(dsub(dy, dx), dsub(dy, dx))))
                    w[unsafe_offset=dst + i * r + j] = made
                    comptime if DUAL:
                        w[unsafe_offset=dst + h + i * r + j] = slope
        else:
            var flip = False
            if op == MI_DET:
                flip = _below_zero(w, a, b, r)
            _linear(w, num, op, dst, a, r, k, c, f, flip, False)
            comptime if DUAL:
                _linear(w, num, op, dst + h, a + h if a >= 0 else a, r, k, c, f, flip, True)
