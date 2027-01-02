# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE NUMBERS OF A BIFURCATION, one unit of each step; the second and third derivatives are the sweeps of continuation/cells_border.mojo, between these.

THE NORMAL FORMS (Yu. A. Kuznetsov, Elements of Applied Bifurcation Theory, sections 5.4 and 10.2). B(x, y) and C(x, y, z) are the second and third
derivatives of f in the state.
  fold    A q = 0, A' p = 0, |q| = 1, p . q = 1:      a = p . B(q, q) / 2
  Hopf    A q = i w q, A' p = - i w p, |q| = 1, p^H q = 1:
          l1 = Re( p^H C(q, q, q~) - 2 p^H B(q, A^-1 B(q, q~)) + p^H B(q~, (2 i w - A)^-1 B(q, q)) ) / (2 w)
The largest entry of q is real and above 0. Below 0, l1 says that the orbits stand on the side where the equilibrium has lost its stability, and are
stable as far as its other directions are.

THE SECOND TANGENT at a branch point. Its two tangents t lie in the null space of G_y, two-dimensional there, and psi . G_yy(t, t) = 0 with psi the left
null vector (the algebraic bifurcation equation: H. B. Keller, 1977). With e1 the vector of that space nearest to the branch and e2 the one beside it,
t = x e1 + y e2 solves a11 x^2 + 2 a12 x y + a22 y^2 = 0.

WHAT MOVES A FOUND POINT: its unknowns x solve a square system G(x; args) = 0, so dx / dargs = - G_x^-1 G_args.

No state, no allocation, no launch."""
from continuation.cells_border import ct_null_of
from continuation.cells_system import ct_dot, ct_given, ct_norm
from continuation.small_lu import lu_made, lu_solved
from continuation.words import (
    CE_HOPF, CH_E, CH_FREE, CH_LARGE, CH_M, CH_N, CH_SELF, CH_W, CK_FOLD, CK_HOPF, CS_FOUND, CS_SCALE, CtEdge, CtRow, EB_BOTH, EB_FIRST, EB_LEFT, EB_ONE, EB_SECOND, EB_TWO,
    EH_II, EH_I_MEAN, EH_I_TWICE, EH_MEAN, EH_PI, EH_PR, EH_QI, EH_QR, EH_RI, EH_RR, EH_R_MEAN, EH_R_TWICE, EH_THIRDS, EH_TWICE, ct_found, ct_n, ct_system,
)
from core.d64_words import (
    D64_HALF, D64_NAN, D64_ONE, D64_TWO, D64_ZERO, dabs, dadd, ddiv, dfrom_int, dgt, dlt, dmul, dneg, dsqrt, dsub, dw,
)
from core.words_up import TailsP

comptime _TWO_PI = dw(6.283185307179586)


@always_inline
def _largest(w: TailsP, at: Int, count: Int) -> Int:
    var best = 0
    for i in range(1, count):  # small-loop(one vector)
        if dgt(dabs(w[unsafe_offset=at + i]), dabs(w[unsafe_offset=at + best])):
            best = i
    return best


@always_inline
def ct_vectors[KIND: Int](u: Int, p: TailsP, b: TailsP, d1: TailsP):
    """q and p from the border that the last solves moved to them. b: the rows."""
    var n = ct_n(p, CH_N)
    var l = CtRow(p)
    var e = CtEdge(p)
    var w = d1.unsafe_offset(u * e.width)
    var qr = e.h + EH_QR * n
    var qi = e.h + EH_QI * n
    var pr = e.h + EH_PR * n
    var pi = e.h + EH_PI * n
    ct_given(p, b.unsafe_offset(u * l.width), l, l.y, w, e.flat)
    comptime if KIND == CK_FOLD:
        var turn = dneg(D64_ONE) if dlt(w[unsafe_offset=e.c + _largest(w, e.c, n)], D64_ZERO) else D64_ONE
        for i in range(n):  # small-loop(the states)
            w[unsafe_offset=qr + i] = dmul(turn, w[unsafe_offset=e.c + i])
            w[unsafe_offset=qi + i] = D64_ZERO
        var along = ct_dot(w, e.b, w, qr, n)
        for i in range(n):  # small-loop(the states)
            w[unsafe_offset=pr + i] = ddiv(w[unsafe_offset=e.b + i], along)
    else:
        comptime assert KIND == CK_HOPF, "continuation/cells_form.mojo: unknown normal form"
        var best = 0
        var most = D64_ZERO
        for i in range(n):  # small-loop(the states)
            var size = dadd(dmul(w[unsafe_offset=e.c + i], w[unsafe_offset=e.c + i]), dmul(w[unsafe_offset=e.c + n + i], w[unsafe_offset=e.c + n + i]))
            if dgt(size, most):
                most = size
                best = i
        var length = dsqrt(most)
        var ur = ddiv(w[unsafe_offset=e.c + best], length)
        var ui = dneg(ddiv(w[unsafe_offset=e.c + n + best], length))
        for i in range(n):  # small-loop(the states)
            var x = w[unsafe_offset=e.c + i]
            var y = w[unsafe_offset=e.c + n + i]
            w[unsafe_offset=qr + i] = dsub(dmul(ur, x), dmul(ui, y))
            w[unsafe_offset=qi + i] = dadd(dmul(ur, y), dmul(ui, x))
        w[unsafe_offset=qi + best] = D64_ZERO
        # p = b / conj(s) = b s / |s|^2 with s = b^H q
        var sr = dadd(ct_dot(w, e.b, w, qr, n), ct_dot(w, e.b + n, w, qi, n))
        var si = dsub(ct_dot(w, e.b, w, qi, n), ct_dot(w, e.b + n, w, qr, n))
        var square = dadd(dmul(sr, sr), dmul(si, si))
        for i in range(n):  # small-loop(the states)
            var x = w[unsafe_offset=e.b + i]
            var y = w[unsafe_offset=e.b + n + i]
            w[unsafe_offset=pr + i] = ddiv(dsub(dmul(x, sr), dmul(y, si)), square)
            w[unsafe_offset=pi + i] = ddiv(dadd(dmul(x, si), dmul(y, sr)), square)


@always_inline
def ct_response(u: Int, p: TailsP, a: TailsP, b: TailsP, d1: TailsP):
    """A^-1 B(q, q~) and (2 i w - A)^-1 B(q, q), from B of the two parts of q. a: the systems; b: the rows."""
    var n = ct_n(p, CH_N)
    var wide = ct_n(p, CH_M)
    var l = CtRow(p)
    var e = CtEdge(p)
    var w = d1.unsafe_offset(u * e.width)
    var g = a.unsafe_offset(u * ct_system(p))
    var turn = dmul(D64_TWO, b[unsafe_offset=u * l.width + l.y + n])
    var mean = e.h + EH_MEAN * n
    var twice = e.h + EH_TWICE * n
    for i in range(n):  # small-loop(the states)
        for j in range(n):  # small-loop(the states)
            w[unsafe_offset=e.a + i * n + j] = g[unsafe_offset=i * wide + j]
        var rr = w[unsafe_offset=e.h + EH_RR * n + i]
        var ii = w[unsafe_offset=e.h + EH_II * n + i]
        w[unsafe_offset=mean + i] = dadd(rr, ii)
        w[unsafe_offset=twice + i] = dsub(rr, ii)
        w[unsafe_offset=twice + n + i] = dmul(D64_TWO, w[unsafe_offset=e.h + EH_RI * n + i])
    if lu_made(w, e.a, e.piv, n) != 0:
        lu_solved(w, e.a, e.piv, n, mean)
    else:
        w[unsafe_offset=mean] = D64_NAN
    var m = 2 * n
    for i in range(m * m):  # small-loop(one matrix)
        w[unsafe_offset=e.a + i] = D64_ZERO
    for i in range(n):  # small-loop(the states: [[-A, -2 w], [2 w, -A]])
        for j in range(n):  # small-loop(the states)
            var x = dneg(g[unsafe_offset=i * wide + j])
            w[unsafe_offset=e.a + i * m + j] = x
            w[unsafe_offset=e.a + (n + i) * m + n + j] = x
        w[unsafe_offset=e.a + i * m + n + i] = dneg(turn)
        w[unsafe_offset=e.a + (n + i) * m + i] = turn
    if lu_made(w, e.a, e.piv, m) != 0:
        lu_solved(w, e.a, e.piv, m, twice)
    else:
        w[unsafe_offset=twice] = D64_NAN


@always_inline
def ct_normal[KIND: Int](u: Int, p: TailsP, b: TailsP, d0: TailsP, d1: TailsP):
    """b: the rows; d1: the borders. d0: the normal form's number, then q's two parts; no numbers where the point was not found."""
    var n = ct_n(p, CH_N)
    var l = CtRow(p)
    var e = CtEdge(p)
    var dst = d0.unsafe_offset(u * (1 + 2 * n))
    var row = b.unsafe_offset(u * l.width)
    var w = d1.unsafe_offset(u * e.width)
    if ct_n(row, l.s + CS_FOUND) == 0:
        for i in range(1 + 2 * n):  # small-loop(a row)
            dst[unsafe_offset=i] = D64_NAN
        return
    var h = e.h
    var pr = h + EH_PR * n
    var pi = h + EH_PI * n
    comptime if KIND == CK_FOLD:
        dst[unsafe_offset=0] = dmul(D64_HALF, ct_dot(w, pr, w, h + EH_RR * n, n))
    else:
        # Re p^H z = pr . Re z + pi . Im z of each term
        var sum = D64_ZERO
        for k in range(4):  # small-loop(p^H C(q, q, q~))
            sum = dadd(sum, w[unsafe_offset=h + EH_THIRDS * n + k])
        var slow = dadd(ct_dot(w, pr, w, h + EH_R_MEAN * n, n), ct_dot(w, pi, w, h + EH_I_MEAN * n, n))
        sum = dsub(sum, dmul(D64_TWO, slow))
        # B(q~, h) = B(qr, hr) + B(qi, hi) + i (B(qr, hi) - B(qi, hr))
        sum = dadd(sum, dadd(ct_dot(w, pr, w, h + EH_R_TWICE * n, n), ct_dot(w, pr, w, h + (EH_I_TWICE + 1) * n, n)))
        sum = dadd(sum, dsub(ct_dot(w, pi, w, h + (EH_R_TWICE + 1) * n, n), ct_dot(w, pi, w, h + EH_I_TWICE * n, n)))
        dst[unsafe_offset=0] = ddiv(sum, dmul(D64_TWO, row[unsafe_offset=l.y + n]))
    for i in range(n):  # small-loop(the states)
        dst[unsafe_offset=1 + i] = w[unsafe_offset=h + EH_QR * n + i]
        dst[unsafe_offset=1 + n + i] = w[unsafe_offset=h + EH_QI * n + i]


@always_inline
def ct_moves(u: Int, p: TailsP, a: TailsP, b: TailsP, d0: TailsP, d1: TailsP):
    """p: of a found point whose system has a column for each number of args behind its own unknowns. a: the systems; b: the rows; d0: E rows of K
    numbers a problem; d1: the units' own words, E (E + 2). A frequency's row is its period's."""
    var l = CtRow(p)
    var n = ct_n(p, CH_N)
    var size = ct_n(p, CH_E)
    var wide = ct_n(p, CH_M)
    var k = wide - size
    var g = a.unsafe_offset(u * ct_system(p))
    var w = d1.unsafe_offset(u * size * (size + 2))
    var to = d0.unsafe_offset(u * size * k)
    var row = b.unsafe_offset(u * l.width)
    for i in range(size):  # small-loop(the equations)
        for j in range(size):  # small-loop(the unknowns)
            w[unsafe_offset=i * size + j] = g[unsafe_offset=i * wide + j]
    var piv = size * size
    var x = piv + size
    var whole = lu_made(w, 0, piv, size) != 0 and ct_n(row, l.s + CS_FOUND) != 0
    for j in range(k):  # small-loop(args)
        var still = ct_n(p, CH_FREE + 1 + j) == ct_n(p, CH_SELF)  # (the parameter that moves: its place in args is a guess)
        if whole and not still:
            for i in range(size):  # small-loop(the equations)
                w[unsafe_offset=x + i] = dneg(g[unsafe_offset=i * wide + size + j])
            lu_solved(w, 0, piv, size, x)
        for i in range(size):  # small-loop(the unknowns)
            var value = D64_NAN
            if whole:
                value = D64_ZERO if still else w[unsafe_offset=x + i]
                if i == n and ct_n(p, CH_W) != 0:
                    var turn = row[unsafe_offset=l.y + n]
                    value = dneg(ddiv(dmul(_TWO_PI, value), dmul(turn, turn)))
            to[unsafe_offset=i * k + j] = value


@always_inline
def ct_gather[KIND: Int](u: Int, p: TailsP, a: TailsP, b: TailsP, c: TailsP, d0: TailsP):
    """The found points' table, d0. c: the points, four words each, the last the place in the table.
    KIND 0: word u of it, from the rows a of the cuts. KIND 1: of a fold or a Hopf point u whose defining system was solved, its numbers from the
    rows a and its form from b (CT_NORMAL); another row stays. KIND 2: of a point that is what p[1] says, its line from the rows b; p[0] is n."""
    var n = ct_n(p, CH_N)
    var wide = ct_found(n)
    comptime if KIND == 0:
        var event = u // wide
        var j = u - event * wide
        var l = CtRow(p)
        var row = a.unsafe_offset(event * l.width)
        var value = D64_NAN  # (the form's number and the line, which a cut does not know)
        if j < n:
            value = row[unsafe_offset=l.y + j]
        elif j == n:
            value = row[unsafe_offset=l.y + l.size - 1]
        elif j == n + 1:
            if ct_n(p, CH_W) != 0:
                value = row[unsafe_offset=l.y + n]
            elif ct_n(p, CH_LARGE) != 0 and ct_n(c, 4 * event + 2) == CE_HOPF:
                value = ddiv(_TWO_PI, row[unsafe_offset=l.s + CS_SCALE])
        elif j == wide - 1:
            value = row[unsafe_offset=l.s + CS_FOUND]
        d0[unsafe_offset=ct_n(c, 4 * event + 3) * wide + j] = value
    elif KIND == 2:
        if ct_n(c, 4 * u + 2) == ct_n(p, 1):
            for i in range(n + 1):  # small-loop(the unknowns)
                d0[unsafe_offset=u * wide + n + 3 + i] = b[unsafe_offset=u * (n + 1) + i]
    else:
        comptime assert KIND == 1, "continuation/cells_form.mojo: unknown part of the found points' table"
        var l = CtRow(p)
        var row = a.unsafe_offset(u * l.width)
        var found = ct_n(row, l.s + CS_FOUND)
        var to = d0.unsafe_offset(ct_n(c, 4 * u + 3) * wide)
        if found == 0:
            if ct_n(p, CH_W) != 0:  # (a Hopf point has no cut to fall back on)
                to[unsafe_offset=wide - 1] = UInt64(0)
            return
        for i in range(n):  # small-loop(the states)
            to[unsafe_offset=i] = row[unsafe_offset=l.y + i]
        to[unsafe_offset=n] = row[unsafe_offset=l.y + l.size - 1]
        if ct_n(p, CH_W) != 0:
            to[unsafe_offset=n + 1] = ddiv(_TWO_PI, row[unsafe_offset=l.y + n])
        to[unsafe_offset=n + 2] = b[unsafe_offset=u * (1 + 2 * n)]
        for i in range(n):  # small-loop(the states)
            to[unsafe_offset=n + 3 + i] = b[unsafe_offset=u * (1 + 2 * n) + 1 + i]
        to[unsafe_offset=2 * n + 3] = D64_ZERO
        to[unsafe_offset=wide - 1] = UInt64(found)


# ---------------------------------------------------------------- where another branch starts


@always_inline
def _put_line(w: TailsP, src: Int, m: Int, dst: TailsP):
    """A line of no direction of its own: its largest number above 0."""
    var length = ct_norm(w, src, m)
    if dlt(w[unsafe_offset=src + _largest(w, src, m)], D64_ZERO):
        length = dneg(length)
    for i in range(m):  # small-loop(one vector)
        dst[unsafe_offset=i] = ddiv(w[unsafe_offset=src + i], length)


@always_inline
def ct_nulls(u: Int, p: TailsP, a: TailsP, b: TailsP, d1: TailsP):
    """e1, e2 and psi of a branch point of equilibria. a: the systems; b: the found points' rows; d1: their borders."""
    var n = ct_n(p, CH_N)
    var m = n + 1
    var l = CtRow(p)
    var e = CtEdge(p)
    var w = d1.unsafe_offset(u * e.width)
    var row = b.unsafe_offset(u * l.width)
    var g = a.unsafe_offset(u * ct_system(p))
    var bordered = e.a + m * m
    var first = e.h + EB_FIRST * n
    var second = e.h + EB_SECOND * n
    var left = e.h + EB_LEFT * n
    ct_given(p, row, l, l.y, w, e.flat)
    for i in range(m):  # small-loop(the unknowns)
        w[unsafe_offset=left + i] = ddiv(D64_ONE, dfrom_int(i + 1))
        w[unsafe_offset=second + i] = ddiv(D64_ONE, dfrom_int(i + 1))
        w[unsafe_offset=first + i] = row[unsafe_offset=l.d + i]
        w[unsafe_offset=e.a + n * m + i] = row[unsafe_offset=l.d + i]
    for i in range(n):  # small-loop(the equations)
        for j in range(m):  # small-loop(the unknowns)
            w[unsafe_offset=e.a + i * m + j] = g[unsafe_offset=i * m + j]
    var whole = ct_null_of(w, e.a, m, bordered, e.piv, left, second, e.v, e.w)
    for j in range(m):  # small-loop(the unknowns)
        w[unsafe_offset=e.a + n * m + j] = w[unsafe_offset=second + j]
        w[unsafe_offset=e.b + j] = w[unsafe_offset=left + j]
    whole = whole and ct_null_of(w, e.a, m, bordered, e.piv, e.b, first, e.v, e.w)
    if not whole:
        w[unsafe_offset=first] = D64_NAN


@always_inline
def ct_switch(u: Int, p: TailsP, b: TailsP, d0: TailsP, d1: TailsP):
    """The other tangent from the three second derivatives: n + 1 numbers a point; no numbers where there is no other branch."""
    var n = ct_n(p, CH_N)
    var m = n + 1
    var l = CtRow(p)
    var e = CtEdge(p)
    var w = d1.unsafe_offset(u * e.width)
    var dst = d0.unsafe_offset(u * m)
    for i in range(m):  # small-loop(the unknowns)
        dst[unsafe_offset=i] = D64_NAN
    if ct_n(b, u * l.width + l.s + CS_FOUND) == 0:
        return
    var left = e.h + EB_LEFT * n
    var one = ct_dot(w, left, w, e.h + EB_ONE * n, n)
    var both = ct_dot(w, left, w, e.h + EB_BOTH * n, n)
    var two = ct_dot(w, left, w, e.h + EB_TWO * n, n)
    var inside = dsub(dmul(both, both), dmul(one, two))
    if dlt(inside, D64_ZERO):
        return  # (an isolated point)
    var root = dsqrt(inside)
    var far = dneg(dadd(both, dneg(root) if dlt(both, D64_ZERO) else root))
    for i in range(m):  # small-loop(the unknowns)
        w[unsafe_offset=e.v + i] = dadd(dmul(two, w[unsafe_offset=e.h + EB_FIRST * n + i]), dmul(far, w[unsafe_offset=e.h + EB_SECOND * n + i]))
    _put_line(w, e.v, m, dst)


@always_inline
def ct_doubled(u: Int, p: TailsP, a: TailsP, b: TailsP, d0: TailsP, d1: TailsP):
    """Where an orbit doubles its period: the unit vector that M turns over, and 0 for the parameter."""
    var n = ct_n(p, CH_N)
    var l = CtRow(p)
    var e = CtEdge(p)
    var wide = ct_n(p, CH_M)
    var w = d1.unsafe_offset(u * e.width)
    var dst = d0.unsafe_offset(u * (n + 1))
    var g = a.unsafe_offset(u * ct_system(p))
    for i in range(n):  # small-loop(the states)
        for j in range(n):  # small-loop(the states)
            var x = g[unsafe_offset=i * wide + j]
            w[unsafe_offset=e.a + i * n + j] = dadd(x, D64_TWO) if i == j else x
        w[unsafe_offset=e.b + i] = ddiv(D64_ONE, dfrom_int(i + 1))
        w[unsafe_offset=e.c + i] = ddiv(D64_ONE, dfrom_int(i + 1))
        dst[unsafe_offset=i] = D64_NAN
    dst[unsafe_offset=n] = D64_NAN
    if ct_n(b, u * l.width + l.s + CS_FOUND) == 0 or not ct_null_of(w, e.a, n, e.a + n * n, e.piv, e.b, e.c, e.v, e.w):
        return
    _put_line(w, e.c, n, dst)
    dst[unsafe_offset=n] = D64_ZERO
