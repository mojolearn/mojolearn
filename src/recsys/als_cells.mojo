# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT STANDS AROUND ALTERNATING LEAST SQUARES, one thread a line: its loss, its half-step transposed, and why a user's score is what it is. The
half-step itself is the library's one (x_decomp/als_cells.mojo, which mojolearn.AlternatingLeastSquares runs too; recsys/run.mojo
`Products.least_squares` asks for it), and a line's matrix and right side are made here by the same `als_gather`. With the other side's rows y_j
held, line u's row x is the least of

  ALS_RAISED   sum over every j of c_uj (p_uj - x.y_j)^2 + reg |x|^2, c = 1 + alpha |r| and p = 1 where r > 0 is stored, c = 1 + alpha |r| and p = 0
               where r < 0 is, c = 1 and p = 0 everywhere else:  (Y'Y + sum_stored alpha |r| y y' + reg) x = sum_(r > 0) (1 + alpha r) y
               (feedback 'implicit'; Hu, Koren and Volinsky 2008)
  ALS_RATED    sum over the stored j of (r_uj - x.y_j)^2 + reg |x|^2:  (sum y y' + reg) x = sum r y   (feedback 'explicit')

A system that is not positive definite answers NaN, which the entry refuses in words.

THE LAUNCH: b the other side's rows, c Y'Y, d the side's values, e reg and alpha, g the threads' scratch; p the matrix' ints. Each thread writes its
own row and its own scratch. float32 by the pinned operations, every sum in the entries' order; no state."""
from cde.column import CdeCell
from checks.numerics import _nd_nan
from core.pinned_scalar import pk_a, pk_fma, pk_inf, pk_m, pk_s
from optimize.linalg_body import opt_cholesky, opt_cholesky_solve, opt_copy, opt_dot, opt_sum_sq
from pkpd.bodies import FPtr, IPtr
from recsys.words import RI_A, RI_COLS, RI_IDX, RI_K, RI_PTR, ri, ri_at, ri_from
from x_decomp.als_cells import ALS_RAISED, ALS_RATED, als_aim, als_extra, als_gather


@always_inline
def _add_scaled(dst: FPtr, by: Float32, y: FPtr, n: Int):
    for i in range(n):
        dst[unsafe_offset=i] = pk_fma(by, y[unsafe_offset=i], dst[unsafe_offset=i])


@always_inline
def _fill(x: FPtr, n: Int, value: Float32):
    for i in range(n):
        x[unsafe_offset=i] = value


@always_inline
def als_system[W: Int](line: Int, b: FPtr, c: FPtr, d: FPtr, e: FPtr, m: FPtr, x: FPtr, p: IPtr):
    """The matrix of row `line` at m (its lower triangle whole) and its right side at x."""
    als_gather[W](d, b, c, m, x, p.unsafe_offset(ri(p, RI_PTR)), p.unsafe_offset(ri(p, RI_IDX)), line, 0, ri(p, RI_K), e[unsafe_offset=0],
                  e[unsafe_offset=1])


struct AlsLoss[W: Int](CdeCell):
    """Row `item`'s part of the loss (module note), without the other side's penalty: a the user rows, b the items', c Y'Y, d side 0's values,
    e reg and alpha, h a number a row. The pairs not stored are x'Y'Y x less the stored ones' squares."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        var wide = ri(p, RI_K)
        var x = a.unsafe_offset(item * wide)
        var sum = pk_m(e[unsafe_offset=0], opt_sum_sq(x, wide))
        comptime if Self.W != ALS_RATED:
            for i in range(wide):
                sum = pk_fma(x[unsafe_offset=i], opt_dot(c.unsafe_offset(i * wide), x, wide), sum)
        for t in range(ri_from[0](p, item), ri_from[0](p, item + 1)):
            var v = d[unsafe_offset=t]
            var score = opt_dot(x, b.unsafe_offset(ri_at[0](p, t) * wide), wide)
            comptime if Self.W == ALS_RATED:
                var off = pk_s(v, score)
                sum = pk_fma(off, off, sum)
            else:
                var off = pk_s(Float32(1) if v > Float32(0) else Float32(0), score)
                sum = pk_fma(pk_a(Float32(1), als_extra[Self.W](v, e[unsafe_offset=1])), pk_m(off, off), pk_s(sum, pk_m(score, score)))
        h[unsafe_offset=item] = sum


struct AlsWeights[W: Int](CdeCell):
    """What the pairs of row `item` weigh in all, a number a row at h: a stored one its weight (of ratings 1), one that is not stored 1 (of
    ratings nothing). d side 0's values, e as above."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        var first = ri_from[0](p, item)
        var last = ri_from[0](p, item + 1)
        var sum = Float32(last - first)
        comptime if Self.W != ALS_RATED:
            sum = Float32(ri(p, RI_COLS))
            for t in range(first, last):
                sum = pk_a(sum, als_extra[Self.W](d[unsafe_offset=t], e[unsafe_offset=1]))
        h[unsafe_offset=item] = sum


struct TimesNumber(CdeCell):
    """h[item] times e[0], in its place."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        h[unsafe_offset=item] = pk_m(h[unsafe_offset=item], e[unsafe_offset=0])


struct RowSize(CdeCell):
    """e[0] |row `item` of a|^2 at h[k + item]; RI_K numbers a row."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        var wide = ri(p, RI_K)
        h[unsafe_offset=k + item] = pk_m(e[unsafe_offset=0], opt_sum_sq(a.unsafe_offset(item * wide), wide))


struct AlsWhy[W: Int](CdeCell):
    """Why user 0 scores item RI_A as it does: with A the user's matrix and w = A^-1 y_i, the score x.y_i is the sum over the liked j of
    aim_j y_j.w (x_decomp/als_cells.mojo; ALS_RAISED: 1 + alpha r_j). b the item rows, c, d, e as above, g the scratch (the matrix, then w); f[0] the score, h[j] item j's part."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        var wide = ri(p, RI_K)
        var alpha = e[unsafe_offset=1]
        var w = g.unsafe_offset(wide * wide)
        als_system[Self.W](0, b, c, d, e, g, w, p)
        opt_copy(w, b.unsafe_offset(ri(p, RI_A) * wide), wide)
        if opt_cholesky(g, wide):
            opt_cholesky_solve(g, wide, w)
        else:
            _fill(w, wide, _nd_nan())
        var sum = Float32(0)
        for t in range(ri_from[0](p, 0), ri_from[0](p, 1)):
            var j = ri_at[0](p, t)
            var v = d[unsafe_offset=t]
            var part = pk_m(als_aim[Self.W](v, als_extra[Self.W](v, alpha)), opt_dot(b.unsafe_offset(j * wide), w, wide))
            # (an entry may be stored twice; h holds -inf where there is none)
            h[unsafe_offset=j] = pk_a(h[unsafe_offset=j], part) if h[unsafe_offset=j] > -pk_inf() else part
            sum = pk_a(sum, part)
        f[unsafe_offset=0] = sum


# ---------------------------------------------------------------- the half-step transposed


struct AlsPair[W: Int](CdeCell):
    """Line `item`'s row x at f and l = A^-1 g at h, g its gradient (a), by one factor: b, c, d, e, g, p as above, wide x wide of g a slot."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        var wide = ri(p, RI_K)
        var own = g.unsafe_offset(slot * wide * wide)
        var x = f.unsafe_offset(item * wide)
        var l = h.unsafe_offset(item * wide)
        als_system[Self.W](item, b, c, d, e, own, x, p)
        opt_copy(l, a.unsafe_offset(item * wide), wide)
        if opt_cholesky(own, wide):
            opt_cholesky_solve(own, wide, x)
            opt_cholesky_solve(own, wide, l)
        else:
            _fill(x, wide, _nd_nan())
            _fill(l, wide, _nd_nan())


struct AlsOtherBack[W: Int](CdeCell):
    """The gradient in row `item` of the other side: sum over its lines u of aim l_u - extra (l_u (y.x_u) + x_u (y.l_u)), and of the implicit form
    less (L'X + X'L) y, what Y'Y moves. a the rows x, b the other side's, c L'X, d side 1's values, e as above, f the rows l, h the answer."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        var wide = ri(p, RI_K)
        var y = b.unsafe_offset(item * wide)
        var dst = h.unsafe_offset(item * wide)
        for i in range(wide):
            var own = Float32(0)
            comptime if Self.W == ALS_RAISED:
                for j in range(wide):
                    own = pk_s(own, pk_m(pk_a(c[unsafe_offset=i * wide + j], c[unsafe_offset=j * wide + i]), y[unsafe_offset=j]))
            dst[unsafe_offset=i] = own
        for t in range(ri_from[1](p, item), ri_from[1](p, item + 1)):
            var u = ri_at[1](p, t) * wide
            var x = a.unsafe_offset(u)
            var l = f.unsafe_offset(u)
            var v = d[unsafe_offset=t]
            var extra = als_extra[Self.W](v, e[unsafe_offset=1])
            _add_scaled(dst, pk_s(als_aim[Self.W](v, extra), pk_m(extra, opt_dot(y, x, wide))), l, wide)
            _add_scaled(dst, -pk_m(extra, opt_dot(y, l, wide)), x, wide)


struct AlsValuesBack[W: Int](CdeCell):
    """The gradient in the numbers of a dense matrix' row `item`, 0 at a 0 (no entry is there): a the rows x, b the other side's, d side 0's values,
    e as above, f the rows l, h the answer, rows x columns."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        var wide = ri(p, RI_K)
        var cols = ri(p, RI_COLS)
        var dst = h.unsafe_offset(item * cols)
        _fill(dst, cols, Float32(0))
        for t in range(ri_from[0](p, item), ri_from[0](p, item + 1)):
            var j = ri_at[0](p, t)
            var y = b.unsafe_offset(j * wide)
            var made = opt_dot(f.unsafe_offset(item * wide), y, wide)
            comptime if Self.W == ALS_RAISED:
                var score = opt_dot(a.unsafe_offset(item * wide), y, wide)
                if d[unsafe_offset=t] > Float32(0):
                    made = pk_m(pk_m(e[unsafe_offset=1], made), pk_s(Float32(1), score))
                else:
                    made = pk_m(pk_m(e[unsafe_offset=1], made), score)
            dst[unsafe_offset=j] = made
