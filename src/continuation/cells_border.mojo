# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SINGULAR EQUATION OF A FOLD AND OF A HOPF POINT, and the sweeps over the program of f's product that it, the normal forms and the branch points are
made of. One unit of each step; every problem has its border and its thread's words in one row (`CtEdge`).

THE EQUATION (the minimally augmented system: A. Griewank and G. Reddien, 1984; W. Govaerts, 2000; Yu. Kuznetsov, Elements of Applied Bifurcation
Theory, 10.2). With J = df/du and vectors b, c the number g of

    [ J   b ] [v]   [0]                [ J'  c ] [w]   [0]
    [ c'  0 ] [g] = [1]   ,  and with  [ b'  0 ] [g] = [1]

is 0 exactly where J is singular, and moves by dg = - w' (dJ) v. Of a Hopf point J stands for J - i w in complex numbers:
dg = - w^H (dJ) v + i dw w^H v. Its real form is [[J, w], [-w, J]] with the border's [[re, -im], [im, re]]; the transpose of that is the real form of
the conjugate transpose. b and c move to w / |w| and v / |v| each time, which are the null vectors when the point is found: g keeps its zeros whatever
they are.

THE SWEEPS, over P(t, y, args, w, v) = (df / d(t, y, args)) v (continuation/program.mojo), one kernel each, which is why they are steps:
  CT_PULL   seed' (dJ) v in everything f takes: one pullback
  CT_ALONG  f''(v, y): one tangent
  CT_THIRD  seed' f'''(v, v, .) and its product with a vector: the pullback's own tangent

No state, no allocation, no launch."""
from continuation.cells_system import ct_dot, ct_given, ct_norm, ct_place
from continuation.small_lu import lu_bordered, lu_made, lu_solved, lu_turned, lu_unit
from continuation.words import CH_E, CH_FREE, CH_M, CH_N, CH_PP, CK_FOLD, CK_HOPF, CtEdge, CtRow, ct_n, ct_system
from core.d64_words import D64, D64_NAN, D64_ONE, D64_ZERO, dadd, ddiv, dfrom_int, dgt, dmul, dneg, dsub
from core.words_up import TailsP
from usermodel.eval import (
    um_adjoints_zeroed, um_backward, um_backward_tangent, um_forward, um_header, um_load_inputs, um_read_inputs, um_tangent,
)
from usermodel.words import UH_OUT, UH_SLOTS


@always_inline
def ct_edge_start(unit: Int, p: TailsP, d1: TailsP):
    """The first border: numbers of no symmetry, so that a null vector with one is not perpendicular to them."""
    var e = CtEdge(p)
    var w = d1.unsafe_offset(unit * e.width)
    for i in range(2 * e.n):  # small-loop(the vectors)
        var x = ddiv(D64_ONE, dfrom_int(i + 1 if i < e.n else 2 * (i - e.n) + 3))
        w[unsafe_offset=e.b + i] = x
        w[unsafe_offset=e.c + i] = x


@always_inline
def ct_null_of(w: TailsP, a: Int, m: Int, mat: Int, piv: Int, b: Int, c: Int, v: Int, l: Int) -> Bool:
    """w[c ..] and w[b ..] become the unit null vectors of the m x m matrix at w[a] and of its transpose, by the bordered solves; v and l: m + 1
    numbers each. False: a bordered matrix is singular."""
    for _ in range(4):  # small-loop(each turn makes what is left of the others smaller by the ratio of the two least singular values)
        lu_bordered(w, a, m, b, c, mat)
        if lu_made(w, mat, piv, m + 1) == 0:
            return False
        lu_unit(w, v, m + 1, m)
        lu_solved(w, mat, piv, m + 1, v)
        lu_unit(w, l, m + 1, m)
        lu_turned(w, mat, piv, m + 1, l)
        ct_normed(w, v, c, m)
        ct_normed(w, l, b, m)
    return True


@always_inline
def ct_normed(w: TailsP, src: Int, dst: Int, count: Int):
    var size = ct_norm(w, src, count)
    if not dgt(size, D64_ZERO):
        return  # (not finite, or none: what stood there stays)
    for i in range(count):  # small-loop(one vector)
        w[unsafe_offset=dst + i] = ddiv(w[unsafe_offset=src + i], size)


@always_inline
def ct_border[KIND: Int](unit: Int, p: TailsP, a: TailsP, d0: TailsP, d1: TailsP):
    """The two solves, and what the pullbacks are added to, 0. a: the problems' rows; d0: the system, whose first n rows CT_COLUMN has made."""
    var n = ct_n(p, CH_N)
    var wide = ct_n(p, CH_M)
    var l = CtRow(p)
    var e = CtEdge(p)
    var row = a.unsafe_offset(unit * l.width)
    var j_at = d0.unsafe_offset(unit * ct_system(p))
    var w = d1.unsafe_offset(unit * e.width)
    ct_given(p, row, l, l.y, w, e.flat)
    for i in range(2 * e.given):  # small-loop(the numbers f takes, for g's two parts)
        w[unsafe_offset=e.pull + i] = D64_ZERO
    var m = n + 1
    comptime if KIND == CK_FOLD:
        for i in range(n):  # small-loop(the rows)
            for j in range(n):  # small-loop(a row)
                w[unsafe_offset=e.a + i * m + j] = j_at[unsafe_offset=i * wide + j]
            w[unsafe_offset=e.a + i * m + n] = w[unsafe_offset=e.b + i]
            w[unsafe_offset=e.a + n * m + i] = w[unsafe_offset=e.c + i]
        w[unsafe_offset=e.a + n * m + n] = D64_ZERO
    else:
        comptime assert KIND == CK_HOPF, "continuation/cells_border.mojo: unknown singular equation"
        m = 2 * n + 2
        var turn = row[unsafe_offset=l.y + n]
        for i in range(m * m):  # small-loop(one matrix)
            w[unsafe_offset=e.a + i] = D64_ZERO
        for i in range(n):  # small-loop(the rows)
            var upper = e.a + i * m
            var lower = e.a + (n + i) * m
            for j in range(n):  # small-loop(a row)
                w[unsafe_offset=upper + j] = j_at[unsafe_offset=i * wide + j]
                w[unsafe_offset=lower + n + j] = j_at[unsafe_offset=i * wide + j]
            w[unsafe_offset=upper + n + i] = turn
            w[unsafe_offset=lower + i] = dneg(turn)
            var re = w[unsafe_offset=e.b + i]
            var im = w[unsafe_offset=e.b + n + i]
            w[unsafe_offset=upper + 2 * n] = re
            w[unsafe_offset=upper + 2 * n + 1] = dneg(im)
            w[unsafe_offset=lower + 2 * n] = im
            w[unsafe_offset=lower + 2 * n + 1] = re
            var cre = w[unsafe_offset=e.c + i]
            var cim = w[unsafe_offset=e.c + n + i]
            w[unsafe_offset=e.a + 2 * n * m + i] = cre
            w[unsafe_offset=e.a + 2 * n * m + n + i] = cim
            w[unsafe_offset=e.a + (2 * n + 1) * m + i] = dneg(cim)
            w[unsafe_offset=e.a + (2 * n + 1) * m + n + i] = cre
    var one = m - 1 if KIND == CK_FOLD else m - 2
    lu_unit(w, e.v, m, one)
    lu_unit(w, e.w, m, one)
    if lu_made(w, e.a, e.piv, m) == 0:
        for i in range(m):  # small-loop(no solution: the correction fails on what is not a number)
            w[unsafe_offset=e.v + i] = D64_NAN
            w[unsafe_offset=e.w + i] = D64_NAN
        return
    lu_solved(w, e.a, e.piv, m, e.v)
    lu_turned(w, e.a, e.piv, m, e.w)


@always_inline
def ct_bordered[KIND: Int](unit: Int, p: TailsP, d0: TailsP, d1: TailsP):
    """g and its rows from the solves and the pullbacks; then the border moved."""
    var n = ct_n(p, CH_N)
    var wide = ct_n(p, CH_M)
    var e = CtEdge(p)
    var to = d0.unsafe_offset(unit * ct_system(p))
    var values = ct_n(p, CH_E) * wide
    var w = d1.unsafe_offset(unit * e.width)
    var parts = 1 if KIND == CK_FOLD else 2
    for part in range(parts):  # small-loop(g's parts)
        for j in range(wide):  # small-loop(the unknowns' columns)
            var place = ct_place(p, j)
            to[unsafe_offset=(n + part) * wide + j] = w[unsafe_offset=e.pull + part * e.given + place] if place >= 0 else D64_ZERO
        to[unsafe_offset=values + n + part] = w[unsafe_offset=e.v + parts * n + part]
    comptime if KIND == CK_HOPF:  # i dw w^H v = dw (- im + i re)
        var re = ct_dot(w, e.w, w, e.v, 2 * n)
        var im = dsub(ct_dot(w, e.w, w, e.v + n, n), ct_dot(w, e.w + n, w, e.v, n))
        to[unsafe_offset=n * wide + n] = dneg(im)
        to[unsafe_offset=(n + 1) * wide + n] = re
    ct_normed(w, e.w, e.b, parts * n)
    ct_normed(w, e.v, e.c, parts * n)


# ---------------------------------------------------------------- the sweeps: b holds the places of their vectors in a problem's words


@always_inline
def _product_at(pp: TailsP, w: TailsP, e: CtEdge, v: Int, own: Int):
    """P evaluated in w[e.scratch ..] at the point of w[e.flat ..] and the vector w[v ..]: of the states, and with `own` not 0 of the parameter at
    that place of f's numbers behind them. Its cotangent is 0."""
    for i in range(e.n + e.given):  # small-loop(the cotangent and the direction)
        w[unsafe_offset=e.flat + e.given + i] = D64_ZERO
    var to = e.flat + e.given + e.n
    for i in range(e.n):  # small-loop(the states)
        w[unsafe_offset=to + 1 + i] = w[unsafe_offset=v + i]
    if own != 0:
        w[unsafe_offset=to + own] = w[unsafe_offset=v + e.n]
    um_load_inputs[DType.uint64](pp, w.unsafe_offset(e.scratch), w.unsafe_offset(e.flat))
    um_forward[DType.uint64](pp, w.unsafe_offset(e.scratch))


@always_inline
def _tangent_along(pp: TailsP, w: TailsP, e: CtEdge, y: Int, own: Int):
    """P's tangent along the vector w[y ..] of its point, behind the values and the adjoints of its scratch."""
    for i in range(2 * e.given + e.n):  # small-loop(P's inputs)
        w[unsafe_offset=e.along + i] = D64_ZERO
    for i in range(e.n):  # small-loop(the states)
        w[unsafe_offset=e.along + 1 + i] = w[unsafe_offset=y + i]
    if own != 0:
        w[unsafe_offset=e.along + own] = w[unsafe_offset=y + e.n]
    var s = w.unsafe_offset(e.scratch)
    var tan = s.unsafe_offset(2 * um_header[DType.uint64](pp, UH_SLOTS))
    um_load_inputs[DType.uint64](pp, tan, w.unsafe_offset(e.along))
    um_tangent[DType.uint64](pp, s, tan)


@always_inline
def ct_pull(unit: Int, p: TailsP, b: TailsP, c: TailsP, d1: TailsP):
    """b: v, the seed, where the gradient is added, and whether it is taken off."""
    var e = CtEdge(p)
    var w = d1.unsafe_offset(unit * e.width)
    var pp = c.unsafe_offset(ct_n(p, CH_PP))
    var s = w.unsafe_offset(e.scratch)
    _product_at(pp, w, e, ct_n(b, 0), 0)
    var answer = um_header[DType.uint64](pp, UH_OUT)
    if answer < 0:  # (a program whose product is a constant)
        return
    var adj = um_adjoints_zeroed[DType.uint64](pp, s)
    for i in range(e.n):  # small-loop(the states)
        adj[unsafe_offset=answer + i] = w[unsafe_offset=ct_n(b, 1) + i]
    um_backward[DType.uint64](pp, s)
    um_read_inputs[DType.uint64](pp, adj, w.unsafe_offset(e.along))
    var to = ct_n(b, 2)
    for i in range(e.given):  # small-loop(the numbers f takes)
        var x = w[unsafe_offset=e.along + i]
        w[unsafe_offset=to + i] = dsub(w[unsafe_offset=to + i], x) if ct_n(b, 3) != 0 else dadd(w[unsafe_offset=to + i], x)


@always_inline
def ct_along(unit: Int, p: TailsP, b: TailsP, c: TailsP, d1: TailsP):
    """b: v, y, where f''(v, y) goes, and whether the parameter stands behind the states of both."""
    var e = CtEdge(p)
    var w = d1.unsafe_offset(unit * e.width)
    var pp = c.unsafe_offset(ct_n(p, CH_PP))
    var own = 1 + e.n + ct_n(p, CH_FREE) if ct_n(b, 3) != 0 else 0
    _product_at(pp, w, e, ct_n(b, 0), own)
    _tangent_along(pp, w, e, ct_n(b, 1), own)
    var answer = um_header[DType.uint64](pp, UH_OUT)
    var tan = e.scratch + 2 * um_header[DType.uint64](pp, UH_SLOTS)
    for i in range(e.n):  # small-loop(the states)
        w[unsafe_offset=ct_n(b, 2) + i] = w[unsafe_offset=tan + answer + i] if answer >= 0 else D64_ZERO


@always_inline
def ct_third(unit: Int, p: TailsP, b: TailsP, c: TailsP, d1: TailsP):
    """b: v, the seed, x, and where the number seed . f'''(v, v, x) goes."""
    var e = CtEdge(p)
    var w = d1.unsafe_offset(unit * e.width)
    var pp = c.unsafe_offset(ct_n(p, CH_PP))
    var s = w.unsafe_offset(e.scratch)
    var slots = um_header[DType.uint64](pp, UH_SLOTS)
    var answer = um_header[DType.uint64](pp, UH_OUT)
    w[unsafe_offset=ct_n(b, 3)] = D64_ZERO
    if answer < 0:
        return
    _product_at(pp, w, e, ct_n(b, 0), 0)
    _tangent_along(pp, w, e, ct_n(b, 0), 0)
    var adj = um_adjoints_zeroed[DType.uint64](pp, s)
    for i in range(e.n):  # small-loop(the states)
        adj[unsafe_offset=answer + i] = w[unsafe_offset=ct_n(b, 1) + i]
    um_backward[DType.uint64](pp, s)
    var moved = s.unsafe_offset(3 * slots)
    for i in range(slots):  # small-loop(a small program's words)
        moved[unsafe_offset=i] = D64_ZERO
    um_backward_tangent[DType.uint64](pp, s, s.unsafe_offset(2 * slots), moved)
    um_read_inputs[DType.uint64](pp, moved, w.unsafe_offset(e.along))
    w[unsafe_offset=ct_n(b, 3)] = ct_dot(w, e.along + 1, w, ct_n(b, 2), e.n)
