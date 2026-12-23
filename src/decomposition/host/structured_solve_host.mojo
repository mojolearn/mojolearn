# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE STRUCTURED SOLVES AND THE QR UPDATES (lane w746, 2026-12-23): the bodies of scipy.linalg's solve_banded,
solveh_banded, cholesky_banded, cho_solve_banded, solve_toeplitz, qr_update, qr_insert, qr_delete and cdf2rdf.

HOST ONLY, BY NATURE, on every column: each of these is one chain of n steps, step k reading what step k - 1 wrote, with
a handful of operations per step (the bandwidth squared; one vector for Levinson's recursion; two rows for a rotation). A
launch per step would cost more than the step, and one device thread for the chain is slower than one core. So they run in
float64 on the host's cores, whatever the library's device: the systems of a stack and the right-hand sides are split over
the cores, a chain is not. Every product goes through `identical_mul64`, so no host fuses it into an addition and x86-64
and Arm give the same words.

Searched before adding: x_decomp's LU and the Cholesky estimator factor dense matrices (n^2 words, n^3 work); no banded,
Toeplitz or updating body in src/. No state."""
from std.math import sqrt
from checks.numerics import identical_mul64
from core.host_parallel import host_parallelize

comptime SHPtr = MutPointer[Float64, MutUntrackedOrigin]
comptime SHIntPtr = MutPointer[Int32, MutUntrackedOrigin]


@always_inline
def sh_at(words: List[Float64]) -> SHPtr:
    """The words of a list the caller names again after the last use of the pointer."""
    return SHPtr(unsafe_from_address=Int(words.unsafe_ptr()))


# ---------------------------------------------------------------- banded LU with partial pivoting (LAPACK gbtrf, gbtrs)


def band_factor(w: SHPtr, n: Int, l: Int, u: Int, piv: SHIntPtr) -> Bool:
    """A = P L U in place: A(i, j) at w[(l + u + i - j) n + j], 2 l + u + 1 rows of n words (the first l rows, the fill,
    are zeros before). False for an exactly zero pivot."""
    var kv = l + u
    var last = 0  # the last column a row exchange or an update has reached
    for j in range(n):  # (the chain: step j reads the rows steps j - l .. j - 1 updated)
        var km = min(l, n - 1 - j)
        var p = 0
        var most = abs(w.unsafe_load(kv * n + j))
        for i in range(1, km + 1):
            var v = abs(w.unsafe_load((kv + i) * n + j))
            if v > most:
                most = v
                p = i
        piv.unsafe_store(j, Int32(j + p))
        if most == Float64(0.0):
            return False
        last = max(last, min(j + u + p, n - 1))
        if p != 0:
            for c in range(j, last + 1):
                var one = (kv + j - c) * n + c
                var two = one + p * n
                var held = w.unsafe_load(one)
                w.unsafe_store(one, w.unsafe_load(two))
                w.unsafe_store(two, held)
        var pivot = w.unsafe_load(kv * n + j)
        for i in range(1, km + 1):
            var f = w.unsafe_load((kv + i) * n + j) / pivot
            w.unsafe_store((kv + i) * n + j, f)
            if f == Float64(0.0):
                continue
            for c in range(j + 1, last + 1):
                var at = (kv + j + i - c) * n + c
                w.unsafe_store(at, w.unsafe_load(at) - identical_mul64(f, w.unsafe_load((kv + j - c) * n + c)))
    return True


def band_solve(w: SHPtr, n: Int, l: Int, u: Int, piv: SHIntPtr, x: SHPtr):
    """x (n words) becomes A^-1 x from `band_factor`'s words."""
    var kv = l + u
    for j in range(n):
        var p = Int(piv.unsafe_load(j))
        if p != j:
            var held = x.unsafe_load(j)
            x.unsafe_store(j, x.unsafe_load(p))
            x.unsafe_store(p, held)
        var v = x.unsafe_load(j)
        for i in range(1, min(l, n - 1 - j) + 1):
            x.unsafe_store(j + i, x.unsafe_load(j + i) - identical_mul64(w.unsafe_load((kv + i) * n + j), v))
    for back in range(n):
        var j = n - 1 - back
        var v = x.unsafe_load(j) / w.unsafe_load(kv * n + j)
        x.unsafe_store(j, v)
        for i in range(max(0, j - kv), j):
            x.unsafe_store(i, x.unsafe_load(i) - identical_mul64(w.unsafe_load((kv + i - j) * n + j), v))


# ---------------------------------------------------------------- banded Cholesky (LAPACK pbtrf, pbtrs)


@always_inline
def _low(n: Int, u: Int, lower: Bool, i: Int, j: Int) -> Int:
    """Where the entry (i, j), i >= j, of the lower factor is kept: below the diagonal (lower), or as (j, i) of the upper
    one."""
    return (i - j) * n + j if lower else (u - (i - j)) * n + i


def band_cholesky(w: SHPtr, n: Int, u: Int, lower: Bool) -> Int:
    """The Cholesky factor of a banded matrix in place, in its own form (u + 1 rows of n words); the order of the first
    leading minor that is not positive definite, or 0."""
    for j in range(n):
        var d = w.unsafe_load(_low(n, u, lower, j, j))
        if not (d > Float64(0.0)):
            return j + 1
        d = sqrt(d)
        w.unsafe_store(_low(n, u, lower, j, j), d)
        var end = min(j + u, n - 1)
        for i in range(j + 1, end + 1):
            w.unsafe_store(_low(n, u, lower, i, j), w.unsafe_load(_low(n, u, lower, i, j)) / d)
        for k in range(j + 1, end + 1):
            var f = w.unsafe_load(_low(n, u, lower, k, j))
            for i in range(k, end + 1):
                var at = _low(n, u, lower, i, k)
                w.unsafe_store(at, w.unsafe_load(at) - identical_mul64(w.unsafe_load(_low(n, u, lower, i, j)), f))
    return 0


def band_cholesky_solve(w: SHPtr, n: Int, u: Int, lower: Bool, x: SHPtr):
    """x (n words) becomes (L L^T)^-1 x from `band_cholesky`'s words."""
    for j in range(n):
        var v = x.unsafe_load(j) / w.unsafe_load(_low(n, u, lower, j, j))
        x.unsafe_store(j, v)
        for i in range(j + 1, min(j + u, n - 1) + 1):
            x.unsafe_store(i, x.unsafe_load(i) - identical_mul64(w.unsafe_load(_low(n, u, lower, i, j)), v))
    for back in range(n):
        var j = n - 1 - back
        var v = x.unsafe_load(j)
        for i in range(j + 1, min(j + u, n - 1) + 1):
            v -= identical_mul64(w.unsafe_load(_low(n, u, lower, i, j)), x.unsafe_load(i))
        x.unsafe_store(j, v / w.unsafe_load(_low(n, u, lower, j, j)))


# ---------------------------------------------------------------- Levinson's recursion (scipy.linalg._solve_toeplitz)


def levinson_solve(c: SHPtr, r: SHPtr, n: Int, b: SHPtr, x: SHPtr) -> Bool:
    """T x = b for the Toeplitz matrix of first column c and first row r (r[0] unread), n >= 1. g and h solve the leading
    systems with the reversed next row and column as right-hand sides. False when a leading minor is exactly singular."""
    var gl = List[Float64](length=n, fill=Float64(0.0))
    var hl = List[Float64](length=n, fill=Float64(0.0))
    var g = sh_at(gl)
    var h = sh_at(hl)
    var d = c.unsafe_load(0)
    if d == Float64(0.0):
        return False
    x.unsafe_store(0, b.unsafe_load(0) / d)
    if n == 1:
        return True
    g.unsafe_store(0, r.unsafe_load(1) / d)
    h.unsafe_store(0, c.unsafe_load(1) / d)
    var whole = True
    for m in range(1, n):  # (the chain: the order m + 1 from the order m)
        var num = -b.unsafe_load(m)
        var den = -d
        for j in range(m):
            num += identical_mul64(c.unsafe_load(m - j), x.unsafe_load(j))
            den += identical_mul64(c.unsafe_load(m - j), g.unsafe_load(m - j - 1))
        if den == Float64(0.0):
            whole = False
            break
        var v = num / den
        x.unsafe_store(m, v)
        for j in range(m):
            x.unsafe_store(j, x.unsafe_load(j) - identical_mul64(v, g.unsafe_load(m - j - 1)))
        if m == n - 1:
            break
        var gn = -r.unsafe_load(m + 1)
        var hn = -c.unsafe_load(m + 1)
        var gd = -d
        for j in range(m):
            gn += identical_mul64(r.unsafe_load(m - j), g.unsafe_load(j))
            hn += identical_mul64(c.unsafe_load(m - j), h.unsafe_load(j))
            gd += identical_mul64(r.unsafe_load(m - j), h.unsafe_load(m - j - 1))
        if gd == Float64(0.0):
            whole = False
            break
        var g1 = gn / gd
        var h1 = hn / den
        g.unsafe_store(m, g1)
        h.unsafe_store(m, h1)
        for j in range((m + 1) // 2):
            var k = m - 1 - j
            var gj = g.unsafe_load(j)
            var gk = g.unsafe_load(k)
            var hj = h.unsafe_load(j)
            var hk = h.unsafe_load(k)
            g.unsafe_store(j, gj - identical_mul64(g1, hk))
            g.unsafe_store(k, gk - identical_mul64(g1, hj))
            h.unsafe_store(j, hj - identical_mul64(h1, gk))
            h.unsafe_store(k, hk - identical_mul64(h1, gj))
    _ = len(gl)  # read through their pointers above
    _ = len(hl)
    return whole


# ---------------------------------------------------------------- the QR updates


struct Dense(Copyable, Movable):
    """A rows x cols float64 matrix, row-major."""
    var rows: Int
    var cols: Int
    var w: List[Float64]

    def __init__(out self, rows: Int, cols: Int):
        self.rows = rows
        self.cols = cols
        self.w = List[Float64](length=rows * cols, fill=Float64(0.0))

    def at(self, i: Int, j: Int) -> Float64:
        return self.w[i * self.cols + j]

    def put(mut self, i: Int, j: Int, v: Float64):
        self.w[i * self.cols + j] = v


def _resized(a: Dense, rows: Int, cols: Int, skip_row: Int, skip_rows: Int, skip_col: Int, skip_cols: Int) -> Dense:
    """a copied into rows x cols zeros without its rows skip_row .. + skip_rows - 1 and its columns skip_col .. +
    skip_cols - 1 (as much of it as fits)."""
    var out = Dense(rows, cols)
    var ap = sh_at(a.w)
    var op = sh_at(out.w)
    var a_rows = a.rows
    var a_cols = a.cols

    def row(i: Int) {imm ap, imm op, imm a_rows, imm a_cols, imm cols, imm skip_row, imm skip_rows, imm skip_col,
                      imm skip_cols}:
        var from_row = i if i < skip_row else i + skip_rows
        if from_row >= a_rows:
            return
        for j in range(cols):  # parallel: this task's row
            var from_col = j if j < skip_col else j + skip_cols
            if from_col < a_cols:
                op.unsafe_store(i * cols + j, ap.unsafe_load(from_row * a_cols + from_col))

    host_parallelize(row, rows, rows * cols)
    return out^


@always_inline
def _rotation(a: Float64, b: Float64) -> SIMD[DType.float64, 4]:
    """(c, s, r) with c a + s b = r = sqrt(a^2 + b^2) and c b - s a = 0; b 0: the identity."""
    if b == Float64(0.0):
        return SIMD[DType.float64, 4](Float64(1.0), Float64(0.0), a, Float64(0.0))
    var w = max(abs(a), abs(b))
    var x = a / w
    var y = b / w
    var r = identical_mul64(w, sqrt(identical_mul64(x, x) + identical_mul64(y, y)))
    return SIMD[DType.float64, 4](a / r, b / r, r, Float64(0.0))


@always_inline
def _turn(p: SHPtr, one: Int, two: Int, step: Int, count: Int, c: Float64, s: Float64):
    """The rotation of two lines of `count` words, `step` apart: (c x + s y, c y - s x)."""
    for k in range(count):
        var x = p.unsafe_load(one + k * step)
        var y = p.unsafe_load(two + k * step)
        p.unsafe_store(one + k * step, identical_mul64(c, x) + identical_mul64(s, y))
        p.unsafe_store(two + k * step, identical_mul64(c, y) - identical_mul64(s, x))


def _rotate(mut q: Dense, mut r: Dense, i: Int, j: Int, rot: SIMD[DType.float64, 4], first: Int):
    """Rows i, j of R (from column `first`) and columns i, j of Q turned together: Q R is unchanged."""
    if rot[1] == Float64(0.0):
        return
    if first < r.cols:
        _turn(sh_at(r.w), i * r.cols + first, j * r.cols + first, 1, r.cols - first, rot[0], rot[1])
    _turn(sh_at(q.w), i, j, q.cols, q.rows, rot[0], rot[1])


def _signs(mut q: Dense, mut r: Dense):
    """linalg.qr's sign rule: R's diagonal non-negative, its rows and Q's columns flipped together."""
    for i in range(min(r.rows, r.cols)):  # small-loop(the diagonal)
        if r.at(i, i) < Float64(0.0):
            for j in range(i, r.cols):
                r.put(i, j, -r.at(i, j))
            for k in range(q.rows):
                q.put(k, i, -q.at(k, i))


def _against(q: Dense, u: List[Float64], mut w: List[Float64], mut rest: List[Float64]) -> Float64:
    """w = Q^T u and rest = u - Q w scaled to length 1, both taken twice (Daniel, Gragg, Kaufman and Stewart: one more pass
    makes rest orthogonal to rounding); answers rest's length before the scaling, 0 when u lies in Q's span."""
    var m = q.rows
    var n = q.cols
    w = List[Float64](length=n, fill=Float64(0.0))
    rest = u.copy()
    var before = Float64(0.0)
    for i in range(m):
        before += identical_mul64(u[i], u[i])
    before = sqrt(before)
    for _ in range(2):
        for j in range(n):
            var s = Float64(0.0)
            for i in range(m):
                s += identical_mul64(q.at(i, j), rest[i])
            w[j] += s
            for i in range(m):
                rest[i] -= identical_mul64(s, q.at(i, j))
    var size = Float64(0.0)
    for i in range(m):
        size += identical_mul64(rest[i], rest[i])
    size = sqrt(size)
    if size <= identical_mul64(before, Float64(m) * Float64(2.220446049250313e-16)):
        rest = List[Float64](length=m, fill=Float64(0.0))
        return Float64(0.0)
    for i in range(m):
        rest[i] /= size
    return size


def _widened(q: Dense, column: List[Float64]) -> Dense:
    """Q with one more column."""
    var out = _resized(q, q.rows, q.cols + 1, q.rows, 0, q.cols, 0)
    for i in range(q.rows):
        out.put(i, q.cols, column[i])
    return out^


def _coefficients(q: Dense, u: List[Float64]) -> List[Float64]:
    """Q^T u of a square Q."""
    var w = List[Float64](length=q.cols, fill=Float64(0.0))
    var qp = sh_at(q.w)
    var up = sh_at(u)
    var wp = sh_at(w)
    var m = q.rows
    var n = q.cols

    def column(j: Int) {imm qp, imm up, imm wp, imm m, imm n}:
        var s = Float64(0.0)
        for i in range(m):  # parallel: this task's coefficient
            s += identical_mul64(qp.unsafe_load(i * n + j), up.unsafe_load(i))
        wp.unsafe_store(j, s)

    host_parallelize(column, n, 2 * m * n)
    return w^


def _restore(mut q: Dense, mut r: Dense, first: Int, below: Int):
    """R with `below` entries under the diagonal of every column from `first` on made upper trapezoidal again."""
    for j in range(first, min(r.rows - 1, r.cols)):
        var end = min(j + below, r.rows - 1)
        for i in range(end, j, -1):
            var rot = _rotation(r.at(i - 1, j), r.at(i, j))
            _rotate(q, r, i - 1, i, rot, j)
            r.put(i, j, Float64(0.0))


def qr_rank_one(mut q: Dense, mut r: Dense, u: List[Float64], v: List[Float64]):
    """Q R + u v^T. An economic Q (more rows than columns) is widened by u's part outside its span for the update."""
    var thin = q.rows > q.cols
    var w = List[Float64]()
    if thin:
        var rest = List[Float64]()
        var size = _against(q, u, w, rest)
        w.append(size)
        q = _widened(q, rest)
        r = _resized(r, r.rows + 1, r.cols, r.rows + 1, 0, r.cols, 0)
    else:
        w = _coefficients(q, u)
    for i in range(q.cols - 1, 0, -1):  # (w becomes a multiple of e1, R upper Hessenberg)
        var rot = _rotation(w[i - 1], w[i])
        w[i - 1] = rot[2]
        w[i] = Float64(0.0)
        _rotate(q, r, i - 1, i, rot, i - 1)
    for j in range(r.cols):
        r.put(0, j, r.at(0, j) + identical_mul64(w[0], v[j]))
    _restore(q, r, 0, 1)
    if thin:
        q = _resized(q, q.rows, q.cols - 1, q.rows, 0, q.cols, 0)
        r = _resized(r, r.rows - 1, r.cols, r.rows, 0, r.cols, 0)


def qr_remove_row(mut q: Dense, mut r: Dense, k: Int):
    """Q R without row k."""
    if q.rows > q.cols:
        var unit = List[Float64](length=q.rows, fill=Float64(0.0))
        unit[k] = Float64(1.0)
        var w = List[Float64]()
        var rest = List[Float64]()
        _ = _against(q, unit, w, rest)
        q = _widened(q, rest)
        r = _resized(r, r.rows + 1, r.cols, r.rows + 1, 0, r.cols, 0)
    for i in range(q.cols - 1, 0, -1):  # (row k of Q becomes a multiple of e1, R upper Hessenberg)
        var rot = _rotation(q.at(k, i - 1), q.at(k, i))
        _rotate(q, r, i - 1, i, rot, i - 1)
        q.put(k, i, Float64(0.0))
    q = _resized(q, q.rows - 1, q.cols - 1, k, 1, 0, 1)
    r = _resized(r, r.rows - 1, r.cols, 0, 1, r.cols, 0)


def qr_remove_columns(mut q: Dense, mut r: Dense, k: Int, p: Int):
    """Q R without columns k .. k + p - 1."""
    var thin = q.rows > q.cols
    r = _resized(r, r.rows, r.cols - p, r.rows, 0, k, p)
    _restore(q, r, k, p)
    if thin:
        q = _resized(q, q.rows, q.cols - p, q.rows, 0, q.cols, 0)
        r = _resized(r, r.rows - p, r.cols, r.rows, 0, r.cols, 0)


def qr_add_row(mut q: Dense, mut r: Dense, k: Int, u: List[Float64]):
    """Q R with the row u put before row k."""
    var thin = q.rows > q.cols
    var m = q.rows
    var n = q.cols
    var wide = Dense(m + 1, n + 1)
    for i in range(m):
        var to = i if i < k else i + 1
        for j in range(n):
            wide.put(to, j, q.at(i, j))
    wide.put(k, n, Float64(1.0))
    q = wide^
    r = _resized(r, r.rows + 1, r.cols, r.rows + 1, 0, r.cols, 0)
    for j in range(r.cols):
        r.put(r.rows - 1, j, u[j])
    for j in range(min(r.rows - 1, r.cols)):  # (the new row is taken into the ones above, column by column)
        var rot = _rotation(r.at(j, j), r.at(r.rows - 1, j))
        _rotate(q, r, j, r.rows - 1, rot, j)
        r.put(r.rows - 1, j, Float64(0.0))
    if thin:
        q = _resized(q, q.rows, q.cols - 1, q.rows, 0, q.cols, 0)
        r = _resized(r, r.rows - 1, r.cols, r.rows, 0, r.cols, 0)


def qr_add_column(mut q: Dense, mut r: Dense, k: Int, u: List[Float64], rcond: Float64) -> Bool:
    """Q R with the column u put before column k; False when an economic Q's span holds u to rcond."""
    var w = List[Float64]()
    if q.rows > q.cols:
        var rest = List[Float64]()
        var size = _against(q, u, w, rest)
        var whole = identical_mul64(size, size)
        for j in range(q.cols):
            whole += identical_mul64(w[j], w[j])
        if not (size > identical_mul64(rcond, sqrt(whole))):
            return False
        w.append(size)
        q = _widened(q, rest)
        r = _resized(r, r.rows + 1, r.cols, r.rows + 1, 0, r.cols, 0)
    else:
        w = _coefficients(q, u)
    var wide = Dense(r.rows, r.cols + 1)
    for i in range(r.rows):
        for j in range(r.cols):
            wide.put(i, j if j < k else j + 1, r.at(i, j))
        wide.put(i, k, w[i])
    r = wide^
    for i in range(r.rows - 1, k, -1):  # (the new column's entries below row k, from the bottom)
        var rot = _rotation(r.at(i - 1, k), r.at(i, k))
        _rotate(q, r, i - 1, i, rot, k)
        r.put(i, k, Float64(0.0))
    return True


def qr_finish(mut q: Dense, mut r: Dense):
    """The entries below R's diagonal exactly 0, and the sign rule."""
    for i in range(1, r.rows):
        for j in range(min(i, r.cols)):
            r.put(i, j, Float64(0.0))
    _signs(q, r)


# ---------------------------------------------------------------- cdf2rdf


def pair_starts(im: List[Float32], at: Int, n: Int) -> List[Int]:
    """The rows of the eigenvalues at + 0 .. n - 1 that are not real, in order (consecutive ones are the pairs)."""
    var found = List[Int]()
    for i in range(n):
        if im[at + i] != Float32(0.0):
            found.append(i)
    return found^
