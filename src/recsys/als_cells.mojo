# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ALTERNATING LEAST SQUARES, one thread a line (Hu, Koren and Volinsky 2008; Zhou et al. 2008). With the other side's rows y_j held, line u's
row x is the least of

  implicit   sum over every j of c_uj (p_uj - x.y_j)^2 + reg |x|^2, c = 1 + alpha |r| and p = 1 where r > 0 is stored, c = 1 + alpha |r| and p = 0
             where r < 0 is, c = 1 and p = 0 everywhere else:  (Y'Y + sum_stored alpha |r| y y' + reg) x = sum_(r > 0) (1 + alpha r) y
  explicit   sum over the stored j of (r_uj - x.y_j)^2 + reg |x|^2:  (sum y y' + reg) x = sum r y

by the Cholesky factor of its own small matrix, or by RI_A steps of conjugate gradients from the row it had, which form no matrix. Y'Y is
made once a half-step (recsys/run.mojo `gram_of`). A system that is not positive definite answers NaN, which the entry refuses in words.

THE LAUNCH: a the lines' rows as they were, b the other side's, c Y'Y, d the side's values, e reg and alpha, g the threads' scratch, h the
rows to be; p the matrix' ints. Each thread writes its own row and its own scratch. CARE: a row's entries are read once (a step of the
conjugate gradients: once more). float32 by the pinned operations, every sum in the entries' order; no state."""
from cde.column import CdeCell
from checks.numerics import _nd_nan
from core.pinned_scalar import pk_a, pk_abs, pk_fma, pk_inf, pk_m, pk_q, pk_s
from optimize.linalg_body import opt_cholesky, opt_cholesky_solve, opt_copy, opt_dot, opt_sum_sq
from pkpd.bodies import FPtr, IPtr
from recsys.words import RI_A, RI_COLS, RI_K, ri, ri_at, ri_from


@always_inline
def als_scratch(wide: Int, by_steps: Bool) -> Int:
    """The scratch words of one thread."""
    return 3 * wide if by_steps else wide * wide


@always_inline
def als_extra[EXPLICIT: Bool](r: Float32, alpha: Float32) -> Float32:
    """What a stored r adds to the weight of its y y'."""
    comptime if EXPLICIT:
        return Float32(1)
    else:
        return pk_m(alpha, pk_abs(r))


@always_inline
def als_aim[EXPLICIT: Bool](r: Float32, extra: Float32) -> Float32:
    """Weight times target of a stored r."""
    comptime if EXPLICIT:
        return r
    else:
        return pk_a(Float32(1), extra) if r > Float32(0) else Float32(0)


@always_inline
def _add_scaled(dst: FPtr, by: Float32, y: FPtr, n: Int):
    for i in range(n):
        dst[unsafe_offset=i] = pk_fma(by, y[unsafe_offset=i], dst[unsafe_offset=i])


@always_inline
def als_system[SIDE: Int, EXPLICIT: Bool](line: Int, b: FPtr, c: FPtr, d: FPtr, reg: Float32, alpha: Float32, m: FPtr, x: FPtr, p: IPtr):
    """The lower triangle of the matrix of line `line` of side SIDE at m and its right side at x."""
    var wide = ri(p, RI_K)
    for i in range(wide):
        x[unsafe_offset=i] = Float32(0)
        for j in range(i + 1):
            comptime if EXPLICIT:
                m[unsafe_offset=i * wide + j] = Float32(0)
            else:
                m[unsafe_offset=i * wide + j] = c[unsafe_offset=i * wide + j]
        m[unsafe_offset=i * wide + i] = pk_a(m[unsafe_offset=i * wide + i], reg)
    for e in range(ri_from[SIDE](p, line), ri_from[SIDE](p, line + 1)):
        var y = b.unsafe_offset(ri_at[SIDE](p, e) * wide)
        var r = d[unsafe_offset=e]
        var extra = als_extra[EXPLICIT](r, alpha)
        var aim = als_aim[EXPLICIT](r, extra)
        for i in range(wide):
            var t = pk_m(extra, y[unsafe_offset=i])
            for j in range(i + 1):
                m[unsafe_offset=i * wide + j] = pk_fma(t, y[unsafe_offset=j], m[unsafe_offset=i * wide + j])
            x[unsafe_offset=i] = pk_fma(aim, y[unsafe_offset=i], x[unsafe_offset=i])


@always_inline
def _fill(x: FPtr, n: Int, value: Float32):
    for i in range(n):
        x[unsafe_offset=i] = value


@always_inline
def _times[SIDE: Int, EXPLICIT: Bool](line: Int, v: FPtr, b: FPtr, c: FPtr, d: FPtr, reg: Float32, alpha: Float32, dst: FPtr, p: IPtr):
    """dst = the line's matrix times v, no matrix formed but Y'Y."""
    var wide = ri(p, RI_K)
    for i in range(wide):
        var own = pk_m(reg, v[unsafe_offset=i])
        comptime if not EXPLICIT:
            own = pk_a(own, opt_dot(c.unsafe_offset(i * wide), v, wide))
        dst[unsafe_offset=i] = own
    for e in range(ri_from[SIDE](p, line), ri_from[SIDE](p, line + 1)):
        var y = b.unsafe_offset(ri_at[SIDE](p, e) * wide)
        _add_scaled(dst, pk_m(als_extra[EXPLICIT](d[unsafe_offset=e], alpha), opt_dot(y, v, wide)), y, wide)


struct AlsRow[SIDE: Int, EXPLICIT: Bool, STEPS: Bool](CdeCell):
    """The row of line `item` of side SIDE (module note)."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        var wide = ri(p, RI_K)
        var reg = e[unsafe_offset=0]
        var alpha = e[unsafe_offset=1]
        var x = h.unsafe_offset(item * wide)
        var first = ri_from[Self.SIDE](p, item)
        var last = ri_from[Self.SIDE](p, item + 1)
        if first == last:  # (nothing is stored: the right side is 0)
            _fill(x, wide, Float32(0))
            return
        var own = g.unsafe_offset(slot * als_scratch(wide, Self.STEPS))
        comptime if Self.STEPS:
            _steps[Self.SIDE, Self.EXPLICIT](item, first, last, a, b, c, d, reg, alpha, own, x, p)
        else:
            als_system[Self.SIDE, Self.EXPLICIT](item, b, c, d, reg, alpha, own, x, p)
            if opt_cholesky(own, wide):
                opt_cholesky_solve(own, wide, x)
            else:
                _fill(x, wide, _nd_nan())


@always_inline
def _steps[SIDE: Int, EXPLICIT: Bool](line: Int, first: Int, last: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, reg: Float32, alpha: Float32,
                                      own: FPtr, x: FPtr, p: IPtr):
    """RI_A steps of conjugate gradients from the row the line had."""
    var wide = ri(p, RI_K)
    var r = own
    var s = own.unsafe_offset(wide)
    var t = own.unsafe_offset(2 * wide)
    opt_copy(x, a.unsafe_offset(line * wide), wide)
    _times[SIDE, EXPLICIT](line, x, b, c, d, reg, alpha, t, p)
    for i in range(wide):
        r[unsafe_offset=i] = -t[unsafe_offset=i]
    for e in range(first, last):
        var v = d[unsafe_offset=e]
        _add_scaled(r, als_aim[EXPLICIT](v, als_extra[EXPLICIT](v, alpha)), b.unsafe_offset(ri_at[SIDE](p, e) * wide), wide)
    opt_copy(s, r, wide)
    var size = opt_sum_sq(r, wide)
    for _ in range(ri(p, RI_A)):
        if not (size > Float32(1e-20)):
            return
        _times[SIDE, EXPLICIT](line, s, b, c, d, reg, alpha, t, p)
        var step = pk_q(size, opt_dot(s, t, wide))
        _add_scaled(x, step, s, wide)
        _add_scaled(r, -step, t, wide)
        var now = opt_sum_sq(r, wide)
        var part = pk_q(now, size)
        for i in range(wide):
            s[unsafe_offset=i] = pk_fma(part, s[unsafe_offset=i], r[unsafe_offset=i])
        size = now


struct AlsLoss[EXPLICIT: Bool](CdeCell):
    """Row `item`'s part of the loss (module note), without the other side's penalty: a the user rows, b the items', c Y'Y, d side 0's values,
    e reg and alpha, h a number a row. The pairs not stored are x'Y'Y x less the stored ones' squares."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        var wide = ri(p, RI_K)
        var x = a.unsafe_offset(item * wide)
        var sum = pk_m(e[unsafe_offset=0], opt_sum_sq(x, wide))
        comptime if not Self.EXPLICIT:
            for i in range(wide):
                sum = pk_fma(x[unsafe_offset=i], opt_dot(c.unsafe_offset(i * wide), x, wide), sum)
        for t in range(ri_from[0](p, item), ri_from[0](p, item + 1)):
            var v = d[unsafe_offset=t]
            var score = opt_dot(x, b.unsafe_offset(ri_at[0](p, t) * wide), wide)
            comptime if Self.EXPLICIT:
                var off = pk_s(v, score)
                sum = pk_fma(off, off, sum)
            else:
                var off = pk_s(Float32(1) if v > Float32(0) else Float32(0), score)
                sum = pk_fma(pk_a(Float32(1), als_extra[False](v, e[unsafe_offset=1])), pk_m(off, off), pk_s(sum, pk_m(score, score)))
        h[unsafe_offset=item] = sum


struct RowSize(CdeCell):
    """e[0] |row `item` of a|^2 at h[k + item]; RI_K numbers a row."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        var wide = ri(p, RI_K)
        h[unsafe_offset=k + item] = pk_m(e[unsafe_offset=0], opt_sum_sq(a.unsafe_offset(item * wide), wide))


struct AlsWhy(CdeCell):
    """Why user 0 scores item RI_A as it does: with A the user's matrix and w = A^-1 y_i, the score x.y_i is the sum over the liked j of
    (1 + alpha r_j) y_j.w. b the item rows, c, d, e as in `AlsRow`, g the scratch (the matrix, then w); f[0] the score, h[j] item j's part."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        var wide = ri(p, RI_K)
        var alpha = e[unsafe_offset=1]
        var w = g.unsafe_offset(wide * wide)
        als_system[0, False](0, b, c, d, e[unsafe_offset=0], alpha, g, w, p)
        opt_copy(w, b.unsafe_offset(ri(p, RI_A) * wide), wide)
        if opt_cholesky(g, wide):
            opt_cholesky_solve(g, wide, w)
        else:
            _fill(w, wide, _nd_nan())
        var sum = Float32(0)
        for t in range(ri_from[0](p, 0), ri_from[0](p, 1)):
            var j = ri_at[0](p, t)
            var v = d[unsafe_offset=t]
            var part = pk_m(als_aim[False](v, als_extra[False](v, alpha)), opt_dot(b.unsafe_offset(j * wide), w, wide))
            # (an entry may be stored twice; h holds -inf where there is none)
            h[unsafe_offset=j] = pk_a(h[unsafe_offset=j], part) if h[unsafe_offset=j] > -pk_inf() else part
            sum = pk_a(sum, part)
        f[unsafe_offset=0] = sum


# ---------------------------------------------------------------- the half-step transposed


struct AlsPair[EXPLICIT: Bool](CdeCell):
    """Line `item`'s row x at f and l = A^-1 g at h, g its gradient (a), by one factor: b, c, d, e, g, p as in `AlsRow`."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        var wide = ri(p, RI_K)
        var own = g.unsafe_offset(slot * wide * wide)
        var x = f.unsafe_offset(item * wide)
        var l = h.unsafe_offset(item * wide)
        als_system[0, Self.EXPLICIT](item, b, c, d, e[unsafe_offset=0], e[unsafe_offset=1], own, x, p)
        opt_copy(l, a.unsafe_offset(item * wide), wide)
        if opt_cholesky(own, wide):
            opt_cholesky_solve(own, wide, x)
            opt_cholesky_solve(own, wide, l)
        else:
            _fill(x, wide, _nd_nan())
            _fill(l, wide, _nd_nan())


struct AlsOtherBack[EXPLICIT: Bool](CdeCell):
    """The gradient in row `item` of the other side: sum over its lines u of aim l_u - extra (l_u (y.x_u) + x_u (y.l_u)), and of the implicit form
    less (L'X + X'L) y, what Y'Y moves. a the rows x, b the other side's, c L'X, d side 1's values, e as above, f the rows l, h the answer."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        var wide = ri(p, RI_K)
        var y = b.unsafe_offset(item * wide)
        var dst = h.unsafe_offset(item * wide)
        for i in range(wide):
            var own = Float32(0)
            comptime if not Self.EXPLICIT:
                for j in range(wide):
                    own = pk_s(own, pk_m(pk_a(c[unsafe_offset=i * wide + j], c[unsafe_offset=j * wide + i]), y[unsafe_offset=j]))
            dst[unsafe_offset=i] = own
        for t in range(ri_from[1](p, item), ri_from[1](p, item + 1)):
            var u = ri_at[1](p, t) * wide
            var x = a.unsafe_offset(u)
            var l = f.unsafe_offset(u)
            var v = d[unsafe_offset=t]
            var extra = als_extra[Self.EXPLICIT](v, e[unsafe_offset=1])
            _add_scaled(dst, pk_s(als_aim[Self.EXPLICIT](v, extra), pk_m(extra, opt_dot(y, x, wide))), l, wide)
            _add_scaled(dst, -pk_m(extra, opt_dot(y, l, wide)), x, wide)


struct AlsValuesBack[EXPLICIT: Bool](CdeCell):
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
            comptime if not Self.EXPLICIT:
                var score = opt_dot(a.unsafe_offset(item * wide), y, wide)
                if d[unsafe_offset=t] > Float32(0):
                    made = pk_m(pk_m(e[unsafe_offset=1], made), pk_s(Float32(1), score))
                else:
                    made = pk_m(pk_m(e[unsafe_offset=1], made), score)
            dst[unsafe_offset=j] = made
