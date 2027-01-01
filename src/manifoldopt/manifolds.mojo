# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE MANIFOLDS: the formulas of each, written as tapes (manifoldopt/tape.mojo). Names and conventions are Pymanopt's; the mathematics is P.-A. Absil,
R. Mahony and R. Sepulchre, "Optimization Algorithms on Matrix Manifolds" (Princeton, 2008), and N. Boumal, "An Introduction to Optimization on
Smooth Manifolds" (Cambridge, 2023), with
  Stiefel's exponential     A. Edelman, T. Arias, S. Smith, SIAM J. Matrix Anal. Appl. 20 (1998), 303-353 (the embedded metric)
  and its logarithm         geodesic shooting: D. Bryner, SIAM J. Matrix Anal. Appl. 38 (2017), 1139-1159; R. Zimmermann, K. Huper, SIAM J. Matrix Anal.
                            Appl. 43 (2022), 953-980
  the PSD and elliptope quotients  M. Journee, F. Bach, P.-A. Absil, R. Sepulchre, SIAM J. Optim. 20 (2010), 2327-2351
  the fixed-rank matrices   B. Vandereycken, SIAM J. Optim. 23 (2013), 1214-1236

A FACTOR is one row of a manifold's table; every formula is of ONE copy, at the registers it is given. A product, and the copies of a factor, are the
formula again at the next registers (`each`). A formula never writes over what it reads.

A TANGENT is in the ambient coordinates, but of the rotations and the unitary group, whose tangents are the skew matrix W of the direction X W, and
of the fixed-rank matrices, whose tangents are (Up, M, Vp) for the direction (u M + Up) vt + u Vp'.

Host; once a call. No state."""
from manifoldopt.tape import Tape
from manifoldopt.words import (
    MF_ATANC_ROOT, MF_CLOSE, MF_COS_ROOT, MF_EXP, MF_LOG, MF_ROOT_BELOW, MF_SINC_ROOT, MF_SQRT, MK_ELLIPTOPE, MK_EUCLIDEAN, MK_FIXED_RANK, MK_GRASSMANN,
    MK_OBLIQUE, MK_POSITIVE, MK_PSD_RANK, MK_ROTATIONS, MK_SPD, MK_STIEFEL, MK_UNITARY, RETR_POLAR,
)
from manifoldopt.words import MI_PASS, MI_WORDS, MO_SHOTS_END

comptime _PI = Float64(3.141592653589793)
#: the halvings of an angle before the logarithm of a rotation is a short series
comptime _HALVINGS = 8
#: the shots of a Stiefel logarithm (`_stiefel_log`): 0.55^40 is 4e-11
comptime _SHOTS = 40


struct Factor(Copyable, Movable):
    """One row of a manifold's table."""

    var kind: Int
    var n: Int
    var p: Int
    var k: Int
    var copies: Int
    var retraction: Int

    def __init__(out self, kind: Int, n: Int, p: Int, k: Int, copies: Int, retraction: Int):
        self.kind = kind
        self.n = n
        self.p = p
        self.k = k
        self.copies = copies
        self.retraction = retraction

    def point(self) -> Int:
        """The numbers of a point of one copy."""
        if self.kind == MK_UNITARY:
            return 2 * self.n * self.n
        if self.kind == MK_FIXED_RANK:
            return (self.n + self.p + 1) * self.k
        return self.n * self.p

    def tangent(self) -> Int:
        if self.kind == MK_FIXED_RANK:
            return (self.n + self.p + self.k) * self.k
        return self.point()

    def ambient(self) -> Int:
        """The numbers of what `project` takes."""
        if self.kind == MK_FIXED_RANK:
            return self.n * self.p
        return self.point()

    def dimension(self) -> Int:
        var n = self.n
        var p = self.p
        var k = self.k
        var own = n * p
        if self.kind == MK_OBLIQUE:
            own = (n - 1) * p
        elif self.kind == MK_STIEFEL:
            own = n * p - p * (p + 1) // 2
        elif self.kind == MK_GRASSMANN:
            own = n * p - p * p
        elif self.kind == MK_ROTATIONS:
            own = n * (n - 1) // 2
        elif self.kind == MK_UNITARY:
            own = n * n
        elif self.kind == MK_SPD:
            own = n * (n + 1) // 2
        elif self.kind == MK_PSD_RANK:
            own = n * p - p * (p - 1) // 2
        elif self.kind == MK_ELLIPTOPE:
            own = n * (p - 1) - p * (p - 1) // 2
        elif self.kind == MK_FIXED_RANK:
            own = (n + p - k) * k
        return own * self.copies

    def spread(self) -> Float64:
        """The square of the manifold's typical distance."""
        if self.kind == MK_OBLIQUE:
            return _PI * _PI * Float64(self.p * self.copies)
        if self.kind == MK_ROTATIONS or self.kind == MK_UNITARY:
            return _PI * _PI * Float64(self.n * self.copies)
        if self.kind == MK_STIEFEL or self.kind == MK_GRASSMANN:
            return Float64(self.p * self.copies)
        if self.kind == MK_PSD_RANK:
            return Float64((10 + self.p) * (10 + self.p))
        if self.kind == MK_ELLIPTOPE:
            return Float64(100 * self.p * self.p)
        if self.kind == MK_FIXED_RANK:
            return Float64(self.dimension() * self.dimension())
        return Float64(self.dimension())

    def has_exponential(self) -> Bool:
        """No closed form is known of the fixed-rank matrices' geodesics in the space of all matrices."""
        return self.kind != MK_FIXED_RANK

    def has_logarithm(self) -> Bool:
        """Nor of the elliptope's logarithm, the least over the turns Q of a sum of squared angles."""
        return self.kind != MK_FIXED_RANK and self.kind != MK_ELLIPTOPE

    def title(self) -> String:
        """Its class's name, for a refusal."""
        if self.kind == MK_EUCLIDEAN:
            return String("Euclidean")
        if self.kind == MK_POSITIVE:
            return String("Positive")
        if self.kind == MK_OBLIQUE:
            return String("Sphere") if self.p == 1 else String("Oblique")
        if self.kind == MK_STIEFEL:
            return String("Stiefel")
        if self.kind == MK_GRASSMANN:
            return String("Grassmann")
        if self.kind == MK_ROTATIONS:
            return String("SpecialOrthogonalGroup")
        if self.kind == MK_UNITARY:
            return String("UnitaryGroup")
        if self.kind == MK_SPD:
            return String("SymmetricPositiveDefinite")
        if self.kind == MK_PSD_RANK:
            return String("PSDFixedRank")
        if self.kind == MK_ELLIPTOPE:
            return String("Elliptope")
        return String("FixedRankEmbedded")


# ---------------------------------------------------------------- one copy


def _inner(mut t: Tape, m: Factor, x: Int, u: Int, v: Int, dst: Int):
    """dst[0] = <u, v> at x. A tangent's product with itself (every square length of a search) takes x^-1 u once."""
    var words = m.tangent()
    if m.kind == MK_POSITIVE:
        var a = t.over(u, x, words)
        var b = a if u == v else t.over(v, x, words)
        t.inner(dst, a, b, words)
    elif m.kind == MK_SPD:  # tr(x^-1 u x^-1 v)
        var a = t.solved(x, u, m.n, m.n)
        var b = a if u == v else t.solved(x, v, m.n, m.n)
        var bt = t.turned(b, m.n, m.n)
        t.inner(dst, a, bt, words)
    else:
        t.inner(dst, u, v, words)


def _horizontal(mut t: Tape, x: Int, z: Int, n: Int, k: Int, dst: Int):
    """z less its part along the fibre of Y ~ Y Q: z - Y W, W skew with Y'Y W + W Y'Y = Y'z - z'Y."""
    var gram = t.product(x, x, k, n, k, 1)
    var cross = t.product(x, z, k, n, k, 1)
    var apart = t.skew(cross, k)
    var side = t.plus(apart, apart, k * k)
    var w = t.lyapunov(gram, side, k)
    var along = t.product(x, w, n, k, k)
    t.line(dst, z, along, n * k, -1.0)


def _off_rows(mut t: Tape, x: Int, z: Int, rows: Int, cols: Int, by_column: Bool) -> Int:
    """z less, in each row (or column), its part along x's."""
    var along = t.dots(x, z, rows, cols, by_column)
    var part = t.spread(x, along, rows, cols, by_column)
    return t.plus(z, part, rows * cols, -1.0)


def _group_wide(mut t: Tape, m: Factor, a: Int) -> Int:
    """A matrix of a group in real numbers: itself, or a unitary one's real form."""
    return t.wider(a, m.n) if m.kind == MK_UNITARY else a


def _group_back(mut t: Tape, m: Factor, dst: Int, a: Int):
    if m.kind == MK_UNITARY:
        t.narrow(dst, a, m.n)
    else:
        t.store(dst, a, m.n * m.n)


def _group_order(m: Factor) -> Int:
    return 2 * m.n if m.kind == MK_UNITARY else m.n


def _project(mut t: Tape, m: Factor, x: Int, z: Int, dst: Int):
    """The tangent nearest to the ambient z."""
    var n = m.n
    var p = m.p
    if m.kind == MK_OBLIQUE:
        var made = _off_rows(t, x, z, n, p, True)
        t.store(dst, made, n * p)
    elif m.kind == MK_STIEFEL or m.kind == MK_GRASSMANN:
        var cross = t.product(x, z, p, n, p, 1)
        if m.kind == MK_STIEFEL:
            cross = t.symmetric(cross, p)
        var part = t.product(x, cross, n, p, p)
        t.line(dst, z, part, n * p, -1.0)
    elif m.kind == MK_ROTATIONS or m.kind == MK_UNITARY:
        var order = _group_order(m)
        var a = _group_wide(t, m, x)
        var b = _group_wide(t, m, z)
        var cross = t.product(a, b, order, order, order, 1)
        var made = t.skew(cross, order)
        _group_back(t, m, dst, made)
    elif m.kind == MK_SPD:
        var made = t.symmetric(z, n)
        t.store(dst, made, n * n)
    elif m.kind == MK_PSD_RANK:
        _horizontal(t, x, z, n, p, dst)
    elif m.kind == MK_ELLIPTOPE:
        var flat = _off_rows(t, x, z, n, p, False)
        _horizontal(t, x, flat, n, p, dst)
    elif m.kind == MK_FIXED_RANK:  # n x p ambient, rank k
        var k = m.k
        var vt = x + (n + 1) * k
        var zv = t.product(z, vt, n, p, k, 2)
        var middle = t.product(x, zv, k, n, k, 1)
        var part = t.product(x, middle, n, k, k)
        t.line(dst, zv, part, n * k, -1.0)
        t.store(dst + n * k, middle, k * k)
        var zu = t.product(z, x, p, n, k, 1)
        var other = t.product(vt, zu, k, p, k)
        var more = t.product(vt, other, p, k, k, 1)
        t.line(dst + (n + k) * k, zu, more, p * k, -1.0)
    else:
        t.store(dst, z, n * p)


def _embed(mut t: Tape, m: Factor, x: Int, u: Int, dst: Int):
    """The tangent as a direction in the ambient space."""
    if m.kind == MK_ROTATIONS or m.kind == MK_UNITARY:
        var order = _group_order(m)
        var a = _group_wide(t, m, x)
        var b = _group_wide(t, m, u)
        var made = t.product(a, b, order, order, order)
        _group_back(t, m, dst, made)
    elif m.kind == MK_FIXED_RANK:
        var n = m.n
        var p = m.p
        var k = m.k
        var left = t.product(x, u + n * k, n, k, k)
        var whole = t.plus(left, u, n * k)
        var one = t.product(whole, x + (n + 1) * k, n, k, p)
        var two = t.product(x, u + (n + k) * k, n, k, p, 2)
        t.line(dst, one, two, n * p, 1.0)
    else:
        t.store(dst, u, m.point())


def _to_gradient(mut t: Tape, m: Factor, x: Int, g: Int, dst: Int):
    """The tangent r with <r, u> = the Euclidean product of g and u's direction, for every tangent u."""
    var n = m.n
    var p = m.p
    if m.kind == MK_POSITIVE:
        var one = t.times(g, x, n * p)
        var two = t.times(one, x, n * p)
        t.store(dst, two, n * p)
    elif m.kind == MK_SPD:
        var middle = t.symmetric(g, n)
        var left = t.product(x, middle, n, n, n)
        var made = t.product(left, x, n, n, n)
        t.store(dst, made, n * n)
    elif m.kind == MK_PSD_RANK:
        t.store(dst, g, n * p)  # (horizontal already, for a cost of Y Y')
    elif m.kind == MK_ELLIPTOPE:
        var made = _off_rows(t, x, g, n, p, False)
        t.store(dst, made, n * p)
    elif m.kind == MK_FIXED_RANK:
        _fixed_gradient(t, m, x, g, dst)
    else:
        _project(t, m, x, g, dst)


def _fixed_gradient(mut t: Tape, m: Factor, x: Int, g: Int, dst: Int):
    """`_to_gradient` of the fixed-rank matrices, g the gradients in u, s and vt: what they are of the matrix u diag(s) vt."""
    var n = m.n
    var p = m.p
    var k = m.k
    var s = x + n * k
    var vt = s + k
    var gs = g + n * k
    var gv = gs + k
    var below = t.reciprocal(s, k)
    var uu = t.product(x, g, k, n, k, 1)
    var along = t.product(x, uu, n, k, k)
    var rest = t.plus(g, along, n * k, -1.0)
    var up = t.spread(rest, below, n, k, True)
    t.store(dst, up, n * k)
    var vv = t.product(vt, gv, k, p, k, 2)
    var gvt = t.turned(gv, k, p)
    var beside = t.product(vt, vv, p, k, k, 1)
    var left = t.plus(gvt, beside, p * k, -1.0)
    var vp = t.spread(left, below, p, k, True)
    t.store(dst + (n + k) * k, vp, p * k)
    var gaps = t.gaps(s, k)
    var ua = t.skew(uu, k)
    var va = t.skew(vv, k)
    var one = t.times(gaps, ua, k * k)
    var first = t.spread(one, s, k, k, True)
    var two = t.times(gaps, va, k * k)
    var second = t.spread(two, s, k, k, False)
    var both = t.plus(first, second, k * k)
    var middle = t.diagonal(gs, k)
    t.line(dst + n * k, middle, both, k * k, 2.0)  # (`skew` halves)


def _to_hessian(mut t: Tape, m: Factor, x: Int, g: Int, h: Int, u: Int, dst: Int):
    """The Riemannian Hessian along u from the Euclidean gradient g and the Euclidean Hessian's product h with u's direction."""
    var n = m.n
    var p = m.p
    if m.kind == MK_POSITIVE:
        var one = t.times(h, x, n * p)
        var two = t.times(one, x, n * p)
        var three = t.times(u, g, n * p)
        var four = t.times(three, x, n * p)
        t.line(dst, two, four, n * p, 1.0)
    elif m.kind == MK_OBLIQUE:
        var flat = _off_rows(t, x, h, n, p, True)
        var bend = t.dots(x, g, n, p, True)
        var part = t.spread(u, bend, n, p, True)
        t.line(dst, flat, part, n * p, -1.0)
    elif m.kind == MK_STIEFEL:
        var cross = t.product(x, g, p, n, p, 1)
        var bend = t.symmetric(cross, p)
        var part = t.product(u, bend, n, p, p)
        var rest = t.plus(h, part, n * p, -1.0)
        _project(t, m, x, rest, dst)
    elif m.kind == MK_GRASSMANN:
        var bend = t.product(x, g, p, n, p, 1)
        var part = t.product(u, bend, n, p, p)
        var flat = t.reg(n * p)
        _project(t, m, x, h, flat)
        t.line(dst, flat, part, n * p, -1.0)
    elif m.kind == MK_ROTATIONS or m.kind == MK_UNITARY:
        var order = _group_order(m)
        var a = _group_wide(t, m, x)
        var ga = _group_wide(t, m, g)
        var ha = _group_wide(t, m, h)
        var ua = _group_wide(t, m, u)
        var cross = t.product(a, ga, order, order, order, 1)
        var bend = t.symmetric(cross, order)
        var part = t.product(ua, bend, order, order, order)
        var whole = t.product(a, ha, order, order, order, 1)
        var rest = t.plus(whole, part, order * order, -1.0)
        var made = t.skew(rest, order)
        _group_back(t, m, dst, made)
    elif m.kind == MK_SPD:  # x sym(h) x + sym(u sym(g) x)
        var hs = t.symmetric(h, n)
        var one = t.product(x, hs, n, n, n)
        var two = t.product(one, x, n, n, n)
        var gs = t.symmetric(g, n)
        var three = t.product(u, gs, n, n, n)
        var four = t.product(three, x, n, n, n)
        var five = t.symmetric(four, n)
        t.line(dst, two, five, n * n, 1.0)
    elif m.kind == MK_ELLIPTOPE:
        var bend = t.dots(g, x, n, p, False)
        var part = t.spread(u, bend, n, p, False)
        var rest = t.plus(h, part, n * p, -1.0)
        _project(t, m, x, rest, dst)  # (what is along x's rows goes with the projection)
    else:
        _project(t, m, x, h, dst)


def _polar(mut t: Tape, a: Int, rows: Int, cols: Int) -> Int:
    """a (a'a)^(-1/2), the orthonormal matrix nearest to a."""
    var gram = t.product(a, a, cols, rows, cols, 1)
    var below = t.of_symmetric(gram, cols, MF_ROOT_BELOW)
    return t.product(a, below, rows, cols, cols)


def _nearest(mut t: Tape, m: Factor, a: Int, rows: Int, cols: Int) -> Int:
    """The retraction of a matrix with orthonormal columns, by the factorization its table names."""
    if m.retraction == RETR_POLAR:
        return _polar(t, a, rows, cols)
    var upper = 0
    return t.orthonormal(a, rows, cols, upper)


def _retract(mut t: Tape, m: Factor, x: Int, u: Int, dst: Int):
    var n = m.n
    var p = m.p
    if m.kind == MK_POSITIVE:
        _exponential(t, m, x, u, dst)
    elif m.kind == MK_OBLIQUE or m.kind == MK_ELLIPTOPE:
        var moved = t.plus(x, u, n * p)
        t.unit(dst, moved, n, p, m.kind == MK_OBLIQUE, MF_ROOT_BELOW)
    elif m.kind == MK_STIEFEL or m.kind == MK_GRASSMANN:
        var moved = t.plus(x, u, n * p)
        var made = _nearest(t, m, moved, n, p)
        t.store(dst, made, n * p)
    elif m.kind == MK_ROTATIONS or m.kind == MK_UNITARY:
        var order = _group_order(m)
        var a = _group_wide(t, m, x)
        var b = _group_wide(t, m, u)
        var along = t.product(a, b, order, order, order)
        var moved = t.plus(a, along, order * order)
        var made = _nearest(t, m, moved, order, order)
        _group_back(t, m, dst, made)
    elif m.kind == MK_SPD:  # x + u + u x^-1 u / 2
        var back = t.solved(x, u, n, n)
        var curve = t.product(u, back, n, n, n)
        var moved = t.plus(x, u, n * n)
        var whole = t.plus(moved, curve, n * n, 0.5)
        var made = t.symmetric(whole, n)
        t.store(dst, made, n * n)
    elif m.kind == MK_FIXED_RANK:
        _fixed_retract(t, m, x, u, dst)
    else:
        t.line(dst, x, u, n * p, 1.0)


def _fixed_retract(mut t: Tape, m: Factor, x: Int, u: Int, dst: Int):
    """The nearest matrix of rank k to X + U, through the singular values of a 2 k x 2 k matrix."""
    var n = m.n
    var p = m.p
    var k = m.k
    var ru = 0
    var rv = 0
    var qu = t.orthonormal(u, n, k, ru)
    var qv = t.orthonormal(u + (n + k) * k, p, k, rv)
    var core = t.reg(4 * k * k)
    t.fill(core, 4 * k * k, 0.0)
    var s = t.diagonal(x + n * k, k)
    var corner = t.plus(s, u + n * k, k * k)
    var rvt = t.turned(rv, k, k)
    t.put(core, 2 * k, corner, k, k)
    t.put(core + k, 2 * k, rvt, k, k)
    t.put(core + 2 * k * k, 2 * k, ru, k, k)
    var values = 0
    var left = t.singular(core, 2 * k, 2 * k, k, values)
    var one = t.product(x, left, n, k, k)
    var two = t.product(qu, left + k * k, n, k, k)
    t.line(dst, one, two, n * k, 1.0)
    t.store(dst + n * k, values, k)
    var right = values + k
    var three = t.product(x + (n + 1) * k, right, p, k, k, 1)
    var four = t.product(qv, right + k * k, p, k, k)
    var v = t.plus(three, four, p * k)
    var vt = t.turned(v, p, k)
    t.store(dst + (n + 1) * k, vt, p * k)


def _roots(mut t: Tape, x: Int, n: Int, mut below: Int) -> Int:
    """x^(1/2) of a symmetric positive definite x, and `below` x^(-1/2)."""
    below = t.of_symmetric(x, n, MF_ROOT_BELOW)
    return t.of_same(x, n, MF_SQRT)


def _between(mut t: Tape, side: Int, a: Int, n: Int) -> Int:
    """side a side, side symmetric."""
    var one = t.product(side, a, n, n, n)
    var two = t.product(one, side, n, n, n)
    return t.symmetric(two, n)


def _exponential(mut t: Tape, m: Factor, x: Int, u: Int, dst: Int):
    var n = m.n
    var p = m.p
    if m.kind == MK_POSITIVE:
        var rate = t.over(u, x, n * p)
        var grown = t.map(rate, n * p, MF_EXP)
        var made = t.times(x, grown, n * p)
        t.store(dst, made, n * p)
    elif m.kind == MK_OBLIQUE or m.kind == MK_ELLIPTOPE:
        # great circles, of the columns or of the rows. The elliptope is the product of its rows' spheres over the turns Y Q, which are
        # isometries: a great circle that leaves along a horizontal tangent stays horizontal, and is the quotient's geodesic
        var by_column = m.kind == MK_OBLIQUE
        var square = t.dots(u, u, n, p, by_column)
        var groups = p if by_column else n
        var c = t.map(square, groups, MF_COS_ROOT)
        var s = t.map(square, groups, MF_SINC_ROOT)
        var one = t.spread(x, c, n, p, by_column)
        var two = t.spread(u, s, n, p, by_column)
        t.line(dst, one, two, n * p, 1.0)
    elif m.kind == MK_GRASSMANN:  # X cos((U'U)^1/2) + U sinc((U'U)^1/2)
        var gram = t.product(u, u, p, n, p, 1)
        var c = t.of_symmetric(gram, p, MF_COS_ROOT)
        var s = t.of_same(gram, p, MF_SINC_ROOT)
        var one = t.product(x, c, n, p, p)
        var two = t.product(u, s, n, p, p)
        t.line(dst, one, two, n * p, 1.0)
    elif m.kind == MK_STIEFEL:  # [X U] exp([[X'U, -U'U], [I, X'U]]) [I; 0] exp(-X'U)
        var w = t.product(x, u, p, n, p, 1)
        var gram = t.product(u, u, p, n, p, 1)
        var less = t.plus(-1, gram, p * p, -1.0)
        var one = t.eye(-1, p, 1.0)
        var block = t.reg(4 * p * p)
        t.put(block, 2 * p, w, p, p)
        t.put(block + p, 2 * p, less, p, p)
        t.put(block + 2 * p * p, 2 * p, one, p, p)
        t.put(block + 2 * p * p + p, 2 * p, w, p, p)
        var grown = t.exponential(block, 2 * p)
        var top = t.reg(p * p)
        var low = t.reg(p * p)
        t.emit_block(top, grown, p, p, 2 * p)
        t.emit_block(low, grown + 2 * p * p, p, p, 2 * p)
        var a = t.product(x, top, n, p, p)
        var b = t.product(u, low, n, p, p)
        var both = t.plus(a, b, n * p)
        var back = t.plus(-1, w, p * p, -1.0)
        var turn = t.exponential(back, p)
        var made = t.product(both, turn, n, p, p)
        t.store(dst, made, n * p)
    elif m.kind == MK_ROTATIONS or m.kind == MK_UNITARY:
        var order = _group_order(m)
        var a = _group_wide(t, m, x)
        var b = _group_wide(t, m, u)
        var turn = t.exponential(b, order)
        var made = t.product(a, turn, order, order, order)
        _group_back(t, m, dst, made)
    elif m.kind == MK_SPD:
        var below = 0
        var root = _roots(t, x, n, below)
        var rate = _between(t, below, u, n)
        var grown = t.of_symmetric(rate, n, MF_EXP)
        var made = _between(t, root, grown, n)
        t.store(dst, made, n * n)
    else:  # (the Euclidean space, and Y + U of the PSD matrices, whose geodesics are the horizontal lines)
        t.line(dst, x, u, n * p, 1.0)


def _turn_log(mut t: Tape, q: Int, n: Int) -> Int:
    """The logarithm of an orthogonal q without the eigenvalue -1: _HALVINGS square roots, (I + q)(2 I + q + q')^(-1/2) each; then
    2 atanh((q - I)(q + I)^-1), whose argument is (2 I + q + q')^-1 (q - q'), in four terms."""
    var now = q
    for _ in range(_HALVINGS):  # small-loop(the halvings)
        var one = t.symmetric(now, n)
        var twice = t.plus(one, one, n * n)
        var gram = t.eye(twice, n, 2.0)
        var below = t.of_symmetric(gram, n, MF_ROOT_BELOW)
        var ahead = t.eye(now, n, 1.0)
        now = t.product(ahead, below, n, n, n)
    var one = t.symmetric(now, n)
    var twice = t.plus(one, one, n * n)
    var gram = t.eye(twice, n, 2.0)
    var off = t.skew(now, n)
    var side = t.plus(off, off, n * n)
    var z = t.solved(gram, side, n, n)
    var square = t.product(z, z, n, n, n)
    var total = t.eye(-1, n, 1.0 / 7.0)
    for k in range(3):  # small-loop(the terms: 1/5, 1/3, 1)
        var grown = t.product(square, total, n, n, n)
        total = t.eye(grown, n, 1.0 / Float64(5 - 2 * k))
    var made = t.product(z, total, n, n, n)
    var whole = t.plus(-1, made, n * n, Float64(2 << _HALVINGS))
    return t.skew(whole, n)


def _stiefel_log(mut t: Tape, x: Int, y: Int, n: Int, p: Int, dst: Int):
    """The Stiefel logarithm by geodesic shooting: from D = the tangent nearest to Y - X, _SHOTS times D <- D + what is left at the geodesic's end q,
    (Y - q) made tangent there and brought back to X.
      S = D X' - X D' = L M', L = [D, -X], M = [X, D];  A = X'D (skew);  the geodesic of the embedded metric ends at q = exp(S) X exp(-A)
      exp(S) = I + L F M', F = f(M'L), f(z) = (e^z - 1) / z, a corner of exp([[M'L, I], [0, 0]])
    V -> exp(S)' V exp(A) is the isometry that takes q to X, so it takes what is tangent at q to what is at X; of one column it is the parallel
    transport along the geodesic. A shot multiplies the error by 1 - sin(e) / e on a sphere of points a distance e apart: 0.16 at 1, 0.55 at 2. So
    _SHOTS serve points within about 2 of each other. Where |Y - q|^2 is not nothing behind them the last factor makes the answer not a number,
    never a tangent that does not lead to Y."""
    var apart = t.plus(y, x, n * p, -1.0)
    var stiefel = Factor(MK_STIEFEL, n, p, 0, 1, RETR_POLAR)
    _project(t, stiefel, x, apart, dst)
    var two = 2 * p
    var left = t.reg(1)
    var ends = List[Int]()  # MO_SHOTS_END: where the instructions stand that leave the shots
    var nothing = 0
    comptime if MO_SHOTS_END:
        nothing = t.constant(1.262177448353619e-29)  # 2^-96
    for shot in range(_SHOTS + 1):  # small-loop(the shots; the last one only looks where the geodesic ends)
        var mark = t.mark()
        var less = t.plus(-1, x, n * p, -1.0)
        var l = t.reg(n * two)
        t.put(l, two, dst, n, p)
        t.put(l + p, two, less, n, p)
        var m = t.reg(n * two)
        t.put(m, two, x, n, p)
        t.put(m + p, two, dst, n, p)
        var inner = t.product(m, l, two, n, two, 1)
        var one = t.eye(-1, two, 1.0)
        var block = t.reg(4 * two * two)
        t.fill(block, 4 * two * two, 0.0)
        t.put(block, 2 * two, inner, two, two)
        t.put(block + two, 2 * two, one, two, two)
        var grown = t.exponential(block, 2 * two)
        var f = t.reg(two * two)
        t.emit_block(f, grown + two, two, two, 2 * two)
        var a = t.product(x, dst, p, n, p, 1)
        var turn = t.exponential(a, p)
        var mx = t.product(m, x, two, n, p, 1)
        var fmx = t.product(f, mx, two, two, p)
        var moved = t.product(l, fmx, n, two, p)
        var ahead = t.plus(x, moved, n * p)
        var q = t.product(ahead, turn, n, p, p, 2)  # (exp(-A) = exp(A)')
        var gap = t.plus(y, q, n * p, -1.0)
        comptime if MO_SHOTS_END:
            if shot < _SHOTS:
                t.inner(left, gap, gap, n * p)
                ends.append(len(t.ins))
                t.emit(MI_PASS, 0, left, 0, 0, 0, 0, nothing)
        if shot == _SHOTS:
            t.inner(left, gap, gap, n * p)
        else:
            var w = t.reg(n * p)
            _project(t, stiefel, q, gap, w)
            var lw = t.product(l, w, two, n, p, 1)
            var flw = t.product(f, lw, two, two, p, 1)
            var back = t.product(m, flw, n, two, p)
            var whole = t.plus(w, back, n * p)
            var home = t.product(whole, turn, n, p, p)
            t.line(dst, dst, home, n * p, 1.0)
        t.back(mark)
    comptime if MO_SHOTS_END:
        for e in range(len(ends)):  # small-loop(the shots: each end leads behind the last one)
            t.ins[ends[e] + 5] = Int32((len(t.ins) - ends[e]) // MI_WORDS - 1)
    var fine = t.map(left, 1, MF_CLOSE)
    t.line(dst, -1, dst, n * p, 1.0, fine)


def _logarithm(mut t: Tape, m: Factor, x: Int, y: Int, dst: Int):
    """The tangent at x whose exponential is y."""
    var n = m.n
    var p = m.p
    if m.kind == MK_POSITIVE:
        var ratio = t.over(y, x, n * p)
        var rate = t.map(ratio, n * p, MF_LOG)
        var made = t.times(x, rate, n * p)
        t.store(dst, made, n * p)
    elif m.kind == MK_OBLIQUE:
        # with w = |y - x|^2, z = |x + y|^2 the angle is 2 atan(sqrt(w / z)) and the sine sqrt(w z) / 2: no arc cosine, whose digits go
        # where the two are close
        var ahead = t.plus(x, y, n * p)
        var apart = t.plus(y, x, n * p, -1.0)
        var w = t.dots(apart, apart, n, p, True)
        var z = t.dots(ahead, ahead, n, p, True)
        var ratio = t.over(w, z, p)
        var arc = t.map(ratio, p, MF_ATANC_ROOT)
        var scale = t.over(arc, z, p)
        var four = t.plus(-1, scale, p, 4.0)
        var flat = _off_rows(t, x, y, n, p, True)
        var made = t.spread(flat, four, n, p, True)
        t.store(dst, made, n * p)
    elif m.kind == MK_GRASSMANN:  # B f(B'B), B = Y (X'Y)^-1 - X, f the arc tangent of the root over it
        var cross = t.product(x, y, p, n, p, 1)
        var gram = t.product(cross, cross, p, p, p, 1)
        var ct = t.turned(cross, p, p)
        var inverse = t.solved(gram, ct, p, p)
        var moved = t.product(y, inverse, n, p, p)
        var b = t.plus(moved, x, n * p, -1.0)
        var square = t.product(b, b, p, n, p, 1)
        var arc = t.of_symmetric(square, p, MF_ATANC_ROOT)
        var made = t.product(b, arc, n, p, p)
        t.store(dst, made, n * p)
    elif m.kind == MK_ROTATIONS or m.kind == MK_UNITARY:
        var order = _group_order(m)
        var a = _group_wide(t, m, x)
        var b = _group_wide(t, m, y)
        var q = t.product(a, b, order, order, order, 1)
        var made = _turn_log(t, q, order)
        _group_back(t, m, dst, made)
    elif m.kind == MK_SPD:
        var below = 0
        var root = _roots(t, x, n, below)
        var ratio = _between(t, below, y, n)
        var rate = t.of_symmetric(ratio, n, MF_LOG)
        var made = _between(t, root, rate, n)
        t.store(dst, made, n * n)
    elif m.kind == MK_STIEFEL:
        _stiefel_log(t, x, y, n, p, dst)
    elif m.kind == MK_PSD_RANK:  # Z Q - Y, Q the turn that brings Z = y nearest to Y = x: the polar factor of Z'Y (X'ZQ is then symmetric)
        var cross = t.product(y, x, p, n, p, 1)
        var turn = _polar(t, cross, p, p)
        var near = t.product(y, turn, n, p, p)
        t.line(dst, near, x, n * p, -1.0)
    else:
        t.line(dst, y, x, n * p, -1.0)


def _distance(mut t: Tape, m: Factor, x: Int, y: Int, dst: Int):
    """dst[0] = the square of the distance."""
    var n = m.n
    var p = m.p
    if m.kind == MK_OBLIQUE:
        var ahead = t.plus(x, y, n * p)
        var apart = t.plus(y, x, n * p, -1.0)
        var w = t.dots(apart, apart, n, p, True)
        var z = t.dots(ahead, ahead, n, p, True)
        var ratio = t.over(w, z, p)
        var arc = t.map(ratio, p, MF_ATANC_ROOT)
        var part = t.times(arc, ratio, p)
        var whole = t.plus(-1, part, p, 4.0)
        t.inner(dst, whole, arc, p)
    elif m.kind == MK_SPD:
        var below = t.of_symmetric(x, n, MF_ROOT_BELOW)
        var ratio = _between(t, below, y, n)
        var rate = t.of_symmetric(ratio, n, MF_LOG)
        t.inner(dst, rate, rate, n * n)
    elif m.kind == MK_POSITIVE:
        var ratio = t.over(y, x, n * p)
        var rate = t.map(ratio, n * p, MF_LOG)
        t.inner(dst, rate, rate, n * p)
    else:
        var way = t.reg(m.tangent())
        _logarithm(t, m, x, y, way)
        t.inner(dst, way, way, m.tangent())


def _transport(mut t: Tape, m: Factor, x: Int, y: Int, u: Int, dst: Int):
    """A tangent at x as one at y, as Pymanopt carries it."""
    if m.kind == MK_EUCLIDEAN or m.kind == MK_ROTATIONS or m.kind == MK_UNITARY or m.kind == MK_SPD:
        t.store(dst, u, m.tangent())
    elif m.kind == MK_POSITIVE:
        var ratio = t.over(y, x, m.tangent())
        var made = t.times(u, ratio, m.tangent())
        t.store(dst, made, m.tangent())
    elif m.kind == MK_FIXED_RANK:
        var whole = t.reg(m.ambient())
        _embed(t, m, x, u, whole)
        _project(t, m, y, whole, dst)
    else:
        _project(t, m, y, u, dst)


def _drawn(mut t: Tape, m: Factor, normals: Int, uniforms: Int, dst: Int):
    """A point from standard normal numbers and numbers of [0, 1)."""
    var n = m.n
    var p = m.p
    var upper = 0
    if m.kind == MK_POSITIVE:
        var made = t.map(normals, n * p, MF_EXP)
        t.store(dst, made, n * p)
    elif m.kind == MK_OBLIQUE or m.kind == MK_ELLIPTOPE:
        t.unit(dst, normals, n, p, m.kind == MK_OBLIQUE, MF_ROOT_BELOW)
    elif m.kind == MK_STIEFEL or m.kind == MK_GRASSMANN:
        var made = t.orthonormal(normals, n, p, upper)
        t.store(dst, made, n * p)
    elif m.kind == MK_ROTATIONS:
        var made = t.orthonormal(normals, n, n, upper)
        var turned = t.proper(made, n)
        t.store(dst, turned, n * n)
    elif m.kind == MK_UNITARY:
        var wide = t.wider(normals, n)
        var made = t.orthonormal(wide, 2 * n, 2 * n, upper)
        t.narrow(dst, made, n)
    elif m.kind == MK_SPD:  # Q diag(1 + uniforms) Q'
        var q = t.orthonormal(normals, n, n, upper)
        var ones = t.reg(n)
        t.fill(ones, n, 1.0)
        var values = t.plus(ones, uniforms, n)
        var scaled = t.spread(q, values, n, n, True)
        var whole = t.product(scaled, q, n, n, n, 2)
        var made = t.symmetric(whole, n)
        t.store(dst, made, n * n)
    elif m.kind == MK_FIXED_RANK:  # singular values that fall: each the one after it and a uniform number more, of (0, 1]
        var k = m.k
        var u = t.orthonormal(normals, n, k, upper)
        t.store(dst, u, n * k)
        var v = t.orthonormal(normals + n * k, p, k, upper)
        var vt = t.turned(v, p, k)
        t.store(dst + (n + 1) * k, vt, p * k)
        var one = t.reg(1)
        t.fill(one, 1, 1.0)
        for i in range(k - 1, -1, -1):  # small-loop(the singular values)
            var gap = t.plus(one, uniforms + i, 1, -1.0)
            if i == k - 1:
                t.store(dst + n * k + i, gap, 1)
            else:
                t.line(dst + n * k + i, dst + n * k + i + 1, gap, 1, 1.0)
    else:
        t.store(dst, normals, n * p)


# ---------------------------------------------------------------- a whole manifold: its factors and their copies

#: what is asked of a manifold
comptime OF_INNER = 0
comptime OF_NORM = 1
comptime OF_DIST = 2
comptime OF_PROJECT = 3
comptime OF_EMBED = 4
comptime OF_GRADIENT = 5
comptime OF_HESSIAN = 6
comptime OF_RETRACT = 7
comptime OF_EXP = 8
comptime OF_LOG = 9
comptime OF_TRANSPORT = 10
comptime OF_MIDDLE = 11
comptime OF_DRAW = 12


struct Manifold(Movable):
    """A product of factors; one factor is itself."""

    var factors: List[Factor]
    var draws: Int   # the numbers a random point takes of each kind

    def __init__(out self, var factors: List[Factor]):
        self.factors = factors^
        self.draws = 0
        for i in range(len(self.factors)):  # small-loop(the factors)
            var most = max(self.factors[i].ambient(), self.factors[i].point())
            self.draws += self.factors[i].copies * most

    def point(self) -> Int:
        var words = 0
        for i in range(len(self.factors)):  # small-loop(the factors)
            words += self.factors[i].copies * self.factors[i].point()
        return words

    def tangent(self) -> Int:
        var words = 0
        for i in range(len(self.factors)):  # small-loop(the factors)
            words += self.factors[i].copies * self.factors[i].tangent()
        return words

    def ambient(self) -> Int:
        var words = 0
        for i in range(len(self.factors)):  # small-loop(the factors)
            words += self.factors[i].copies * self.factors[i].ambient()
        return words

    def dimension(self) -> Int:
        var own = 0
        for i in range(len(self.factors)):  # small-loop(the factors)
            own += self.factors[i].dimension()
        return own

    def spread(self) -> Float64:
        var own = 0.0
        for i in range(len(self.factors)):  # small-loop(the factors)
            own += self.factors[i].spread()
        return own

    def lacks(self, logarithm: Bool) -> String:
        """The first factor without an exponential (or a logarithm); none: no text."""
        for i in range(len(self.factors)):  # small-loop(the factors)
            if not (self.factors[i].has_logarithm() if logarithm else self.factors[i].has_exponential()):
                return self.factors[i].title()
        return String("")

    def holds(self, kind: Int) -> Bool:
        for i in range(len(self.factors)):  # small-loop(the factors)
            if self.factors[i].kind == kind:
                return True
        return False

    def write(self, mut t: Tape, which: Int, x: Int, a: Int, b: Int, c: Int, dst: Int):
        """The instructions of OF_* `which` at the point x with the arguments a, b, c, into dst:
          INNER u, v; NORM u; DIST y; PROJECT z; EMBED u; GRADIENT g; HESSIAN g, h, u; RETRACT, EXP u; LOG y; TRANSPORT y, u; MIDDLE y;
          DRAW a: the normal numbers, b: the uniform ones."""
        var whole = t.mark()
        var sums = which == OF_INNER or which == OF_NORM or which == OF_DIST
        var part = t.reg(1) if sums else 0
        var p_at = 0
        var t_at = 0
        var a_at = 0
        var d_at = 0
        if sums:
            t.fill(dst, 1, 0.0)
        for i in range(len(self.factors)):  # small-loop(the factors)
            ref m = self.factors[i]
            for _ in range(m.copies):  # small-loop(its copies)
                var mark = t.mark()
                if which == OF_INNER:
                    _inner(t, m, x + p_at, a + t_at, b + t_at, part)
                elif which == OF_NORM:
                    _inner(t, m, x + p_at, a + t_at, a + t_at, part)
                elif which == OF_DIST:
                    _distance(t, m, x + p_at, a + p_at, part)
                elif which == OF_PROJECT:
                    _project(t, m, x + p_at, a + a_at, dst + t_at)
                elif which == OF_EMBED:
                    _embed(t, m, x + p_at, a + t_at, dst + a_at)
                elif which == OF_GRADIENT:
                    _to_gradient(t, m, x + p_at, a + p_at, dst + t_at)
                elif which == OF_HESSIAN:
                    _to_hessian(t, m, x + p_at, a + p_at, b + p_at, c + t_at, dst + t_at)
                elif which == OF_RETRACT:
                    _retract(t, m, x + p_at, a + t_at, dst + p_at)
                elif which == OF_EXP:
                    _exponential(t, m, x + p_at, a + t_at, dst + p_at)
                elif which == OF_LOG:
                    _logarithm(t, m, x + p_at, a + p_at, dst + t_at)
                elif which == OF_TRANSPORT:
                    _transport(t, m, x + p_at, a + p_at, b + t_at, dst + t_at)
                elif which == OF_MIDDLE:
                    var way = t.reg(m.tangent())
                    _logarithm(t, m, x + p_at, a + p_at, way)
                    t.line(way, -1, way, m.tangent(), 0.5)
                    _exponential(t, m, x + p_at, way, dst + p_at)
                else:
                    _drawn(t, m, a + d_at, b + d_at, dst + p_at)
                if sums:
                    t.line(dst, dst, part, 1, 1.0)
                t.back(mark)
                p_at += m.point()
                t_at += m.tangent()
                a_at += m.ambient()
                d_at += max(m.ambient(), m.point())
        if which == OF_NORM or which == OF_DIST:
            var root = t.map(dst, 1, MF_SQRT)
            t.store(dst, root, 1)
        t.back(whole)
