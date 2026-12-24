# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""POLE PLACEMENT (lane w804, 2026-12-23): scipy.signal's place_poles (SciPy 1.18.1, _ltisys.py). The gain K for which A - B K
has the poles asked for, by the two published methods SciPy has, each its own:

  'KNV0'  Kautsky, Nichols and van Dooren's method 0: one column of the matrix X of eigenvectors at a time is replaced by the
          vector of its own space nearest to the normal of the others. Real poles only.
  'YT'    Tits and Yang's: two columns at a time, a pair of real poles or a conjugate pair (their sections 6.1 and 6.2), in
          the order of their page 1442; a single real pole takes KNV0's step.

Both raise |det X| until it changes by less than rtol, from the start SciPy takes (the sum of the vectors of each space, whose
base is LAPACK's Householder one). Where B has as many independent columns as A has rows X is the identity. K is not unique
when B has several columns, so its last digits, and with a long iteration its numbers, can differ from SciPy's; the poles do
not. An even number of real poles takes the updates SciPy makes; every iteration reads the one before.

SERIAL BY NATURE, ON THE HOST: a system has a few dozen states at most, each update of X is a factorization of the last one, and
the matrices are a few hundred numbers. float64, every product pinned. No state."""
from std.math import sqrt
from checks.numerics import _nd_nan
from core.fn_entry_kit import FN_C128, FN_F64, FnF64Ptr, FnIntPtr, FnResult, fn_shape_text
from core.host_ran import HOST_RAN_REPORTS, host_ran_text
from signal.filter_forms import char_poly, matrix_given
from signal.more_request import mo_array, mo_complex, mo_word
from signal.poly_math import poly_real, poly_roots
from signal.result_put import put_complex, put_f64, put_number
from signal.sig_math import C64, c64_abs2, c64_add, c64_conj, c64_div, c64_mul, c64_sub, m64

comptime _ZERO = C64(0.0, 0.0)
comptime _ONE = C64(1.0, 0.0)
#: the spacing of 1, and its square root
comptime _EPS = 2.220446049250313e-16
comptime _ROOT_EPS = 1.4901161193847656e-08


struct Dense(Copyable, Movable):
    """A small complex matrix, row-major."""
    var rows: Int
    var cols: Int
    var v: List[C64]

    def __init__(out self, rows: Int, cols: Int):
        self.rows = rows
        self.cols = cols
        self.v = List[C64](length=rows * cols, fill=_ZERO)

    @always_inline
    def at(self, i: Int, j: Int) -> C64:
        return self.v[i * self.cols + j]

    @always_inline
    def put(mut self, i: Int, j: Int, value: C64):
        self.v[i * self.cols + j] = value


def _unit(n: Int) -> Dense:
    var m = Dense(n, n)
    for i in range(n):  # small-loop(the states)
        m.put(i, i, _ONE)
    return m^


def _of(values: List[Float64], rows: Int, cols: Int) -> Dense:
    var m = Dense(rows, cols)
    for k in range(rows * cols):  # small-loop(a system's numbers)
        m.v[k] = C64(values[k], 0.0)
    return m^


def _product(a: Dense, b: Dense, turned: Bool) -> Dense:
    """a b, or (turned) a^H b."""
    var rows = a.cols if turned else a.rows
    var inner = a.rows if turned else a.cols
    var c = Dense(rows, b.cols)
    for i in range(rows):  # small-loop(the states)
        for j in range(b.cols):  # small-loop(the states)
            var s = _ZERO
            for k in range(inner):  # small-loop(the states)
                s = c64_add(s, c64_mul(c64_conj(a.at(k, i)) if turned else a.at(i, k), b.at(k, j)))
            c.put(i, j, s)
    return c^


def _part(a: Dense, first: Int, end: Int) -> Dense:
    """The columns first .. end - 1."""
    var c = Dense(a.rows, end - first)
    for i in range(a.rows):  # small-loop(the states)
        for j in range(first, end):  # small-loop(the columns)
            c.put(i, j - first, a.at(i, j))
    return c^


def _without(a: Dense, i: Int, j: Int) -> Dense:
    """The columns but i and j."""
    var c = Dense(a.rows, a.cols - (1 if i == j else 2))
    var at = 0
    for k in range(a.cols):  # small-loop(the columns)
        if k == i or k == j:
            continue
        for r in range(a.rows):  # small-loop(the states)
            c.put(r, at, a.at(r, k))
        at += 1
    return c^


def _factored(a: Dense, mut r: Dense) -> Dense:
    """The whole Q of a = Q R, and R, by LAPACK's reflections (geqrf): column k's becomes -sign(re) its size, and a column that
    is already so stays."""
    r = a.copy()
    var q = _unit(a.rows)
    for k in range(min(a.rows, a.cols)):  # small-loop(the columns)
        var below = 0.0
        for i in range(k + 1, a.rows):  # small-loop(the rows below)
            below += c64_abs2(r.at(i, k))
        var alpha = r.at(k, k)
        if below == 0.0 and alpha.im == 0.0:
            continue
        var beta = sqrt(c64_abs2(alpha) + below)
        if alpha.re >= 0.0:
            beta = -beta
        var tau = C64((beta - alpha.re) / beta, -alpha.im / beta)
        var scale = c64_div(_ONE, C64(alpha.re - beta, alpha.im))
        var v = List[C64](length=a.rows, fill=_ZERO)
        v[k] = _ONE
        for i in range(k + 1, a.rows):  # small-loop(the rows below)
            v[i] = c64_mul(r.at(i, k), scale)
        for j in range(k, a.cols):  # small-loop(the columns): R <- (I - conj(tau) v v^H) R
            var s = _ZERO
            for i in range(k, a.rows):  # small-loop(the rows)
                s = c64_add(s, c64_mul(c64_conj(v[i]), r.at(i, j)))
            s = c64_mul(s, c64_conj(tau))
            for i in range(k, a.rows):  # small-loop(the rows)
                r.put(i, j, c64_sub(r.at(i, j), c64_mul(v[i], s)))
        for i in range(a.rows):  # small-loop(the rows): Q <- Q (I - tau v v^H)
            var s = _ZERO
            for l in range(k, a.rows):  # small-loop(the columns)
                s = c64_add(s, c64_mul(q.at(i, l), v[l]))
            s = c64_mul(s, tau)
            for l in range(k, a.rows):  # small-loop(the columns)
                q.put(i, l, c64_sub(q.at(i, l), c64_mul(s, c64_conj(v[l]))))
    return q^


struct Singular(Movable):
    """a = U diag(s) V^H, the largest first; a column of U whose s is 0 is 0."""
    var u: Dense
    var v: Dense
    var s: List[Float64]

    def __init__(out self, a: Dense):
        """One-sided Jacobi rotations of the columns until every pair is orthogonal to float64."""
        var w = a.copy()
        var v = _unit(a.cols)
        for _ in range(60):  # small-loop(the sweeps: a dozen at most in practice)
            var turned = False
            for p in range(a.cols - 1):  # small-loop(the pairs of columns)
                for q in range(p + 1, a.cols):  # small-loop(the pairs of columns)
                    var x = 0.0
                    var y = 0.0
                    var g = _ZERO
                    for i in range(a.rows):  # small-loop(the rows)
                        x += c64_abs2(w.at(i, p))
                        y += c64_abs2(w.at(i, q))
                        g = c64_add(g, c64_mul(c64_conj(w.at(i, p)), w.at(i, q)))
                    var size = sqrt(c64_abs2(g))
                    if size == 0.0 or size <= m64(1e-16, sqrt(m64(x, y))):
                        continue
                    turned = True
                    var phase = C64(g.re / size, g.im / size)
                    var zeta = (y - x) / (2.0 * size)
                    var t = 1.0 / (abs(zeta) + sqrt(1.0 + m64(zeta, zeta)))
                    if zeta < 0.0:
                        t = -t
                    var c = 1.0 / sqrt(1.0 + m64(t, t))
                    var s = m64(c, t)
                    _rotated(w, p, q, c, s, phase)
                    _rotated(v, p, q, c, s, phase)
            if not turned:
                break
        var sizes = List[Float64]()
        for j in range(a.cols):  # small-loop(the columns)
            var x = 0.0
            for i in range(a.rows):  # small-loop(the rows)
                x += c64_abs2(w.at(i, j))
            sizes.append(sqrt(x))
        self.u = Dense(a.rows, a.cols)
        self.v = Dense(a.cols, a.cols)
        self.s = List[Float64]()
        var taken = List[Bool](length=a.cols, fill=False)
        for k in range(a.cols):  # small-loop(the columns, the largest first)
            var best = -1
            for j in range(a.cols):  # small-loop(the columns)
                if not taken[j] and (best < 0 or sizes[j] > sizes[best]):
                    best = j
            taken[best] = True
            self.s.append(sizes[best])
            for i in range(a.cols):  # small-loop(the rows)
                self.v.put(i, k, v.at(i, best))
            if sizes[best] > 0.0:
                for i in range(a.rows):  # small-loop(the rows)
                    self.u.put(i, k, C64(w.at(i, best).re / sizes[best], w.at(i, best).im / sizes[best]))


def _rotated(mut m: Dense, p: Int, q: Int, c: Float64, s: Float64, phase: C64):
    """Columns p and q turned by (c, s), q first freed of its phase against p."""
    for i in range(m.rows):  # small-loop(the rows)
        var x = m.at(i, p)
        var y = c64_mul(m.at(i, q), c64_conj(phase))
        m.put(i, p, C64(m64(c, x.re) - m64(s, y.re), m64(c, x.im) - m64(s, y.im)))
        m.put(i, q, C64(m64(s, x.re) + m64(c, y.re), m64(s, x.im) + m64(c, y.im)))


def _eliminated(mut a: Dense, mut b: Dense) -> Float64:
    """b <- a^-1 b by elimination with the largest pivot; |det a|, 0 where it is singular (b is then not the answer)."""
    var n = a.rows
    var det = 1.0
    for k in range(n):  # small-loop(the unknowns)
        var best = k
        for i in range(k + 1, n):  # small-loop(the rows below)
            if c64_abs2(a.at(i, k)) > c64_abs2(a.at(best, k)):
                best = i
        var pivot = a.at(best, k)
        if not (c64_abs2(pivot) > 0.0):
            return 0.0
        det = m64(det, sqrt(c64_abs2(pivot)))
        if best != k:
            for j in range(n):  # small-loop(a row)
                var held = a.at(k, j)
                a.put(k, j, a.at(best, j))
                a.put(best, j, held)
            for j in range(b.cols):  # small-loop(a row)
                var held = b.at(k, j)
                b.put(k, j, b.at(best, j))
                b.put(best, j, held)
        for i in range(k + 1, n):  # small-loop(the rows below)
            var f = c64_div(a.at(i, k), pivot)
            for j in range(k, n):  # small-loop(a row)
                a.put(i, j, c64_sub(a.at(i, j), c64_mul(f, a.at(k, j))))
            for j in range(b.cols):  # small-loop(a row)
                b.put(i, j, c64_sub(b.at(i, j), c64_mul(f, b.at(k, j))))
    for k in range(n - 1, -1, -1):  # small-loop(the unknowns, the last first)
        for j in range(b.cols):  # small-loop(the right-hand sides)
            var s = b.at(k, j)
            for i in range(k + 1, n):  # small-loop(the unknowns after it)
                s = c64_sub(s, c64_mul(a.at(k, i), b.at(i, j)))
            b.put(k, j, c64_div(s, a.at(k, k)))
    return det


def _size_of(x: Dense) -> Float64:
    """|det x|."""
    var a = x.copy()
    var none = Dense(x.rows, 0)
    return _eliminated(a, none)


def _turned(a: Dense) -> Dense:
    """The transpose."""
    var c = Dense(a.cols, a.rows)
    for i in range(a.rows):  # small-loop(the rows)
        for j in range(a.cols):  # small-loop(the columns)
            c.put(j, i, a.at(i, j))
    return c^


def _small(a: Dense) -> Bool:
    """numpy.allclose(a, 0)."""
    for k in range(len(a.v)):  # small-loop(the numbers)
        if not (sqrt(c64_abs2(a.v[k])) <= 1e-8):
            return False
    return True


def _alike(a: Float64, b: Float64) -> Bool:
    """numpy.allclose(a, b)."""
    return abs(a - b) <= 1e-8 + m64(1e-5, abs(b))


def _length(a: Dense) -> Float64:
    var x = 0.0
    for k in range(len(a.v)):  # small-loop(the numbers)
        x += c64_abs2(a.v[k])
    return sqrt(x)


def _by(mut a: Dense, factor: Float64):
    for k in range(len(a.v)):  # small-loop(the numbers)
        a.v[k] = C64(m64(a.v[k].re, factor), m64(a.v[k].im, factor))


def _last(x: Dense, i: Int, j: Int, count: Int) -> Dense:
    """The last `count` vectors of the whole Q of the columns but i and j: their complement."""
    var r = Dense(0, 0)
    var q = _factored(_without(x, i, j), r)
    return _part(q, q.cols - count, q.cols)


def _one_updated(spaces: List[Dense], mut x: Dense, j: Int):
    """KNV0's step: column j."""
    var normal = _last(x, j, j, 1)
    var y = _product(spaces[j], _product(spaces[j], normal, True), False)
    if _small(y):
        return
    _by(y, 1.0 / _length(y))
    for r in range(x.rows):  # small-loop(the states)
        x.put(r, j, y.v[r])


def _leading(values: Singular, side: Dense, own: Int, both: Bool) -> Dense:
    """The first singular vector of `side`, or (both) the first two; unit vectors where the matrix is 0."""
    var count = min(2 if both else 1, side.cols)
    var made = _part(side, 0, count)
    for k in range(count):  # small-loop(one vector or two)
        if values.s[k] == 0.0:
            for i in range(own):  # small-loop(its numbers)
                made.put(i, k, _ONE if i == k else _ZERO)
    return made^


def _pair_updated(spaces: List[Dense], mut x: Dense, i: Int, j: Int, conjugates: Bool):
    """YT's step: columns i and j, two real poles, or the real and imaginary parts of a conjugate pair's vector."""
    var n = x.rows
    var normals = _last(x, i, j, 2)
    # m = S_i^T (u v^T - v u^T) S_j; for a pair u = sqrt 2 (q1 + i q2) and m = S^H (u u^H - conj(u) u^T) S
    var middle = Dense(n, n)
    for r in range(n):  # small-loop(the states)
        for c in range(n):  # small-loop(the states)
            var a = m64(normals.at(r, 0).re, normals.at(c, 1).re)
            var b = m64(normals.at(r, 1).re, normals.at(c, 0).re)
            middle.put(r, c, C64(0.0, 4.0 * (b - a)) if conjugates else C64(a - b, 0.0))
    var m = _product(spaces[i], _product(middle, spaces[j], False), True)
    var values = Singular(m)
    var both = len(values.s) > 1 and _alike(values.s[0], values.s[1])
    var left = _product(spaces[i], _leading(values, values.u, m.rows, both), False)
    var tall = Dense(n if conjugates else 2 * n, left.cols)
    var given = Dense(tall.rows, 1)
    if conjugates:
        tall = left.copy()
        for r in range(n):  # small-loop(the states)
            given.put(r, 0, C64(x.at(r, i).re, x.at(r, j).re))
    else:
        var right = _product(spaces[j], _leading(values, values.v, m.cols, both), False)
        for r in range(n):  # small-loop(the states)
            for c in range(left.cols):  # small-loop(one vector or two)
                tall.put(r, c, left.at(r, c))
                tall.put(n + r, c, right.at(r, c))
            given.put(r, 0, x.at(r, i))
            given.put(n + r, 0, x.at(r, j))
    var made = _product(tall, _product(tall, given, True), False)
    if _small(made):
        made = _part(tall, 0, 1)
    else:
        _by(made, (1.0 if conjugates else 1.4142135623730951) / _length(made))
    for r in range(n):  # small-loop(the states)
        x.put(r, i, C64(made.v[r].re, 0.0))
        x.put(r, j, C64(made.v[r].im if conjugates else made.v[n + r].re, 0.0))


def _add(mut order: List[Int], i: Int, j: Int):
    """The paper's pair (i, j), which counts from 1."""
    order.append(i - 1)
    order.append(j - 1)


def _add_rest(mut order: List[Int], reals: Int, count: Int):
    """The lone real pole, where there is just one, and every conjugate pair."""
    if reals == 1:
        _add(order, 1, 1)
    for r in range(reals, count, 2):  # small-loop(the conjugate pairs)
        _add(order, r + 1, r + 2)


def _update_order(reals: Int, count: Int) -> List[Int]:
    """YT's pairs, from 0, one after another."""
    var order = List[Int]()
    var half = reals // 2
    if reals > 0:
        _add(order, reals, 1)
    for r in range(1, half + reals % 2):  # small-loop(the real poles)
        _add(order, 2 * r, 2 * r + 1)
    for r in range(reals, count, 2):  # small-loop(the conjugate pairs)
        _add(order, r + 1, r + 2)
    for r in range(1, half + 1):  # small-loop(the real poles)
        _add(order, 2 * r - 1, 2 * r)
    _add_rest(order, reals, count)
    for j in range(2, half + reals % 2):  # small-loop(the real poles)
        for i in range(1, half + 1):  # small-loop(the real poles)
            _add(order, i, i + j)
    _add_rest(order, reals, count)
    for j in range(2, half + reals % 2):  # small-loop(the real poles)
        for i in range(half + 1, reals + 1):  # small-loop(the real poles)
            _add(order, i, i + j if i + j <= reals else i + j - reals)
    _add_rest(order, reals, count)
    for i in range(1, half + 1):  # small-loop(the real poles)
        _add(order, i, i + half)
    _add_rest(order, reals, count)
    return order^


def _before(a: C64, b: C64) -> Bool:
    return a.re < b.re or (a.re == b.re and a.im < b.im)


def _placed(mut into: List[C64], z: C64):
    """z in its place in a rising list."""
    var at = len(into)
    while at > 0 and _before(z, into[at - 1]):  # small-loop(the poles)
        at -= 1
    into.insert(at, z)


def _ordered(given: List[C64]) raises -> List[C64]:
    """The real poles rising, then the pairs, the one below the axis first."""
    var reals = List[C64]()
    var pairs = List[C64]()
    for k in range(len(given)):  # small-loop(the poles)
        if given[k].im == 0.0:
            _placed(reals, given[k])
        elif given[k].im < 0.0:
            var found = False
            for l in range(len(given)):  # small-loop(the poles)
                found = found or (given[l].re == given[k].re and given[l].im == -given[k].im)
            if found:
                _placed(pairs, given[k])
    for k in range(len(pairs)):  # small-loop(the pairs)
        reals.append(pairs[k])
        reals.append(c64_conj(pairs[k]))
    if len(reals) != len(given):
        raise Error("ValueError: Complex poles must come with their conjugates")
    return reals^


def _made_poles(closed: List[Float64], x: Dense, reals: Int, blocks: Bool) raises -> List[C64]:
    """The poles of the closed system, `reals` real ones and then conjugate pairs. The diagonal of X^-1 (A - B K) X, X its
    eigenvectors but for rounding, is right to the square of what they lack; (blocks: X is the identity) the matrix itself, whose
    pairs are 2 x 2 blocks. The roots of its characteristic polynomial, which stood here, lose the digits of a dozen states
    (lane w831); they are taken still where X cannot be solved with."""
    var n = x.rows
    var matrix = _of(closed, n, n)
    var turned = matrix.copy()
    if not blocks:
        turned = _product(matrix, x, False)
        var left = x.copy()
        if _eliminated(left, turned) == 0.0:
            return poly_roots(poly_real(char_poly(closed, n)))
    var made = List[C64](capacity=n)
    for k in range(reals):  # small-loop(the real poles)
        made.append(C64(turned.at(k, k).re, 0.0))
    for k in range(reals, n - 1, 2):  # small-loop(the pairs)
        var pole = turned.at(k, k)
        if blocks:
            var one = turned.at(k, k).re
            var two = turned.at(k + 1, k + 1).re
            var half = 0.5 * (one - two)
            var under = -m64(turned.at(k, k + 1).re, turned.at(k + 1, k).re) - m64(half, half)
            pole = C64(0.5 * (one + two), sqrt(max(under, 0.0)))
        made.append(pole)
        made.append(c64_conj(pole))
    return made^


def place_poles(a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises -> FnResult:
    """Arrays 0 A, 1 B, 2 the poles; words 0 the method (0 'YT', 1 'KNV0'), 1 maxiter; float 0 rtol."""
    var ax = mo_array(a, q, 0)
    var bx = mo_array(a, q, 1)
    var px = mo_array(a, q, 2)
    if px.rank() > 1:
        raise Error("ValueError: Poles must be a 1D array like.")
    var asked = mo_complex(px, String("poles"))
    var poles = _ordered(asked)
    var n = 0
    var cols = 0
    var a_values = matrix_given(ax, String("A"), n, cols)
    if n != cols:
        raise Error("ValueError: A must be square")
    var rows = 0
    var p = 0
    var b_values = matrix_given(bx, String("B"), rows, p)
    if rows != n or p < 1 or n < 1:
        raise Error("ValueError: mojolearn.signal.place_poles: A and B must have the same rows, got shapes "
                    + fn_shape_text(ax.dims) + " and " + fn_shape_text(bx.dims))
    if len(poles) > n:
        raise Error("ValueError: maximum number of poles is " + String(n) + " but you asked for " + String(len(poles)))
    if len(poles) < n:
        raise Error("ValueError: number of poles is " + String(len(poles)) + " but you should provide " + String(n))
    var am = _of(a_values, n, n)
    var bm = _of(b_values, n, p)
    var spread_of = bm.copy()  # (a matrix of its own: `bm` is read again below)
    if p > n:
        spread_of = _turned(bm)
    var spread = Singular(spread_of)
    var rank = 0
    for k in range(len(spread.s)):  # small-loop(the singular values)
        if spread.s[k] > m64(m64(spread.s[0], Float64(max(n, p))), _EPS):
            rank += 1
    for k in range(n):  # small-loop(the poles)
        var same = 0
        for l in range(n):  # small-loop(the poles)
            same += 1 if poles[l].re == poles[k].re and poles[l].im == poles[k].im else 0
        if same > rank:
            raise Error("ValueError: at least one of the requested pole is repeated more than rank(B) times")
    var single = mo_word(q, 0) == 1
    var reals = 0
    while reals < n and poles[reals].im == 0.0:  # small-loop(the poles)
        reals += 1
    if single and reals < n:
        raise Error("ValueError: Complex poles are not supported by KNV0")
    var maxiter = mo_word(q, 1)
    var rtol = f[0]
    if maxiter < 1:
        raise Error("ValueError: maxiter must be at least equal to 1")
    if rtol > 1.0:
        raise Error("ValueError: rtol can not be greater than 1")
    var got = 0.0
    var turns = 0.0
    var gain: Dense
    var x: Dense
    var slow = False
    if rank == n:
        # X is the identity, a conjugate pair a block [[re, -im], [im, re]]; K of least size
        var wanted = am.copy()
        _by(wanted, -1.0)
        for k in range(n):  # small-loop(the poles)
            wanted.put(k, k, c64_add(wanted.at(k, k), C64(poles[k].re, 0.0)))
        for k in range(reals, n, 2):  # small-loop(the pairs)
            wanted.put(k, k + 1, c64_sub(wanted.at(k, k + 1), C64(poles[k].im, 0.0)))
            wanted.put(k + 1, k, c64_add(wanted.at(k + 1, k), C64(poles[k].im, 0.0)))
        var r = Dense(0, 0)
        var base = _factored(_turned(bm), r)  # B^T = Q R: K = Q R^-T (P - A)
        var low = Dense(n, n)
        for i in range(n):  # small-loop(the states)
            for j in range(n):  # small-loop(the states)
                low.put(i, j, r.at(j, i))
        if _eliminated(low, wanted) == 0.0:
            raise Error("ValueError: The poles you've chosen can't be placed. Check the controllability matrix and try another "
                        + "set of poles")
        gain = _product(_part(base, 0, n), wanted, False)
        x = _unit(n)
        got = Float64(_nd_nan())
        turns = got
    else:
        var z = Dense(0, 0)
        var u = _factored(bm, z)
        var u1 = _part(u, rank, n)
        var spaces = List[Dense]()
        x = Dense(n, n)
        var j = 0
        while j < n:  # small-loop(the poles, a pair at once)
            var moved = am.copy()
            for i in range(n):  # small-loop(the states)
                moved.put(i, i, c64_sub(moved.at(i, i), poles[j]))
            var r = Dense(0, 0)
            var whole = _factored(_turned(_product(u1, moved, True)), r)
            var space = _part(whole, n - rank, n)
            var first = Dense(n, 1)
            for i in range(n):  # small-loop(the states)
                for k in range(space.cols):  # small-loop(the space's vectors)
                    first.v[i] = c64_add(first.v[i], space.at(i, k))
            _by(first, 1.0 / _length(first))
            var pair = poles[j].im != 0.0
            for i in range(n):  # small-loop(the states)
                x.put(i, j, C64(first.v[i].re, 0.0))
                if pair:
                    x.put(i, j + 1, C64(first.v[i].im, 0.0))
            spaces.append(space.copy())
            if pair:
                spaces.append(space^)
            j += 2 if pair else 1
        if rank > 1:
            var order = _update_order(reals, n)
            var stop = False
            while turns < Float64(maxiter) and not stop:  # driver-loop: over the iterations
                var before = _size_of(x)
                if single:
                    for k in range(n):  # small-loop(the poles)
                        _one_updated(spaces, x, k)
                else:
                    for k in range(0, len(order), 2):  # small-loop(the pairs of poles)
                        if order[k] == order[k + 1]:
                            _one_updated(spaces, x, order[k])
                        else:
                            _pair_updated(spaces, x, order[k], order[k + 1], order[k] >= reals)
                var after = max(_ROOT_EPS, _size_of(x))
                got = abs((after - before) / after)
                stop = got < rtol and after > _ROOT_EPS
                turns += 1.0
            slow = not stop and rtol > 0.0
        for k in range(reals, n - 1, 2):  # small-loop(the pairs): from (re, im) to the pair's own vectors
            for i in range(n):  # small-loop(the states)
                var re = x.at(i, k).re
                var im = x.at(i, k + 1).re
                x.put(i, k, C64(re, -im))
                x.put(i, k + 1, C64(re, im))
        # M = X P X^-1, K = R^-1 U0^T (M - A)
        var xt = _turned(x)
        var side = xt.copy()
        for i in range(n):  # small-loop(the states)
            for k in range(n):  # small-loop(the states)
                side.put(i, k, c64_mul(poles[i], xt.at(i, k)))
        var fine = _eliminated(xt, side) != 0.0 and rank == p
        var m = _turned(side)
        for k in range(n * n):  # small-loop(the matrix)
            m.v[k] = c64_sub(m.v[k], am.v[k])
        gain = _product(_part(u, 0, rank), m, True)
        var top = Dense(rank, rank)
        for i in range(rank):  # small-loop(the inputs)
            for k in range(min(rank, p)):  # small-loop(the inputs)
                top.put(i, k, z.at(i, k))
        if not fine or _eliminated(top, gain) == 0.0:
            raise Error("ValueError: The poles you've chosen can't be placed. Check the controllability matrix and try another "
                        + "set of poles")
    var names: List[String] = [
        String("gain_matrix"), String("computed_poles"), String("requested_poles"), String("X"), String("rtol"), String("nb_iter"),
    ]
    var kinds: List[Int] = [FN_F64, FN_C128, FN_C128, FN_C128, FN_F64, FN_F64]
    var made = FnResult(names^, kinds^)
    var k_values = List[Float64](capacity=p * n)
    var closed = a_values.copy()
    for i in range(p * n):  # small-loop(the gain)
        k_values.append(-gain.v[i].re)
    for i in range(n):  # small-loop(the states)
        for j in range(n):  # small-loop(the states)
            for k in range(p):  # small-loop(the inputs)
                closed[i * n + j] -= m64(b_values[i * p + k], k_values[k * n + j])
    put_f64(made, 0, k_values, [p, n])
    put_complex(made, 1, _ordered(_made_poles(closed, x, reals, rank == n)), [n])
    put_complex(made, 2, poles, [n])
    put_complex(made, 3, x.v, [n, n])
    put_number(made, 4, got)
    put_number(made, 5, turns)
    if slow:
        made.notice(1, "Convergence was not reached after maxiter iterations.\nYou asked for a tolerance of " + String(rtol)
                    + ", we got " + String(got) + ".")
    comptime if HOST_RAN_REPORTS:
        made.notice(1, host_ran_text(String("signal.place_poles"), String("the search for the eigenvectors"),
                                     String("each update of a few hundred numbers reads the one before")))
    return made^
