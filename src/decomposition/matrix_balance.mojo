# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""scipy.linalg.matrix_balance (lane w804, 2026-12-23): LAPACK's gebal in float64 on the host, then SciPy's reading of its
permutation. Every column of the library makes the same words: the norms' products are pinned and the scales are powers of 2,
which round nothing.

BESIDE decomposition/eig_general_cells.mojo's balancing, which linalg.eig runs inside its own kernels: that one scales a
float32 stack by a fixed number of sweeps and permutes nothing, and it keeps its scales to itself; this one answers
SciPy's B, scales and permutation. WHERE: on the host for every device. Each step reads the row and the column that the step
before it changed, so the sweep is serial by nature; the entry's notice says so on a GPU library. No state."""
from std.math import sqrt
from checks.numerics import identical_mul64


struct Balanced(Movable):
    """B (n x n), the scale of each row and column, the permutation, and the part that was scaled."""
    var b: List[Float64]
    var scale: List[Float64]
    var perm: List[Int]

    def __init__(out self, var b: List[Float64], n: Int):
        self.b = b^
        self.scale = List[Float64](length=n, fill=1.0)
        self.perm = List[Int](capacity=n)
        for i in range(n):  # small-loop(one word per row)
            self.perm.append(i)


def _exchange(mut b: List[Float64], n: Int, i: Int, j: Int, last: Int, first: Int):
    """Columns i and j over rows 0 .. last, then rows i and j over columns first .. n - 1."""
    for r in range(last + 1):  # one column
        var v = b[r * n + i]
        b[r * n + i] = b[r * n + j]
        b[r * n + j] = v
    for c in range(first, n):  # one row
        var v = b[i * n + c]
        b[i * n + c] = b[j * n + c]
        b[j * n + c] = v


def _alone(b: List[Float64], n: Int, i: Int, lo: Int, hi: Int, row: Bool) -> Bool:
    """Whether row (else column) i holds nothing but its diagonal over lo .. hi."""
    for j in range(lo, hi + 1):  # one row or column
        if j != i and (b[i * n + j] if row else b[j * n + i]) != 0.0:
            return False
    return True


def balanced(var given: List[Float64], n: Int, permute: Bool, scales: Bool) -> Balanced:
    """gebal of the n x n matrix `given`, n at least 1."""
    var m = Balanced(given^, n)
    var lo = 0
    var hi = n - 1
    var swaps = List[Int](length=n, fill=0)
    for i in range(n):  # small-loop(one word per row)
        swaps[i] = i
    var over = False
    if permute:
        var again = True
        while again and not over:  # driver-loop: over the passes that push a row down
            again = False
            for i in range(hi, -1, -1):  # driver-loop: over the rows, from the last
                if not _alone(m.b, n, i, 0, hi, True):
                    continue
                swaps[hi] = i
                if i != hi:
                    _exchange(m.b, n, i, hi, hi, 0)
                again = True
                if hi == 0:
                    over = True
                    break
                hi -= 1
        again = not over
        while again:  # driver-loop: over the passes that push a column to the left
            again = False
            for j in range(lo, hi + 1):  # driver-loop: over the columns
                if j < lo or not _alone(m.b, n, j, lo, hi, False):
                    continue
                swaps[lo] = j
                if j != lo:
                    _exchange(m.b, n, j, lo, hi, lo)
                again = True
                lo += 1
    if scales and not over:
        _scaled(m, n, lo, hi)
    # LAPACK's order of the exchanges: from the last row up to hi, then from the first column to lo
    for k in range(n - 1, 0 if over else hi, -1):  # small-loop(one exchange per row)
        _turn(m.perm, swaps[k], k)
    for k in range(0 if over else lo):  # small-loop(one exchange per row)
        _turn(m.perm, swaps[k], k)
    return m^


def _turn(mut perm: List[Int], i: Int, j: Int):
    var v = perm[i]
    perm[i] = perm[j]
    perm[j] = v


def _scaled(mut m: Balanced, n: Int, lo: Int, hi: Int):
    """The scales, powers of 2, that bring each row's norm near its column's."""
    comptime least = Float64(1.0020841800044864e-292)  # LAPACK's sfmin1 = safmin / precision
    comptime most = Float64(9.979201547673599e291)  # its reciprocal
    var again = True
    while again:  # driver-loop: over the sweeps
        again = False
        for i in range(lo, hi + 1):  # driver-loop: over the rows, each after the one before it changed the matrix
            var c = 0.0
            var r = 0.0
            for k in range(lo, hi + 1):  # one row and column
                c += identical_mul64(m.b[k * n + i], m.b[k * n + i])
                r += identical_mul64(m.b[i * n + k], m.b[i * n + k])
            c = sqrt(c)
            r = sqrt(r)
            if c == 0.0 or r == 0.0 or c != c or r != r:
                continue
            var ca = 0.0
            for k in range(hi + 1):
                ca = max(ca, abs(m.b[k * n + i]))
            var ra = 0.0
            for k in range(lo, n):
                ra = max(ra, abs(m.b[i * n + k]))
            var before = c + r
            var f = 1.0
            var g = r / 2.0
            while c < g and max(f, max(c, ca)) < most / 2.0 and min(r, min(g, ra)) > 2.0 * least:  # powers of 2
                f *= 2.0
                c *= 2.0
                ca *= 2.0
                r /= 2.0
                g /= 2.0
                ra /= 2.0
            g = c / 2.0
            while g >= r and max(r, ra) < most / 2.0 and min(min(f, c), min(g, ca)) > 2.0 * least:  # powers of 2
                f /= 2.0
                c /= 2.0
                g /= 2.0
                ca /= 2.0
                r *= 2.0
                ra *= 2.0
            if c + r >= 0.95 * before:
                continue
            if f < 1.0 and m.scale[i] < 1.0 and f * m.scale[i] <= least:
                continue
            if f > 1.0 and m.scale[i] > 1.0 and m.scale[i] >= most / f:
                continue
            m.scale[i] *= f
            again = True
            for k in range(lo, n):
                m.b[i * n + k] /= f
            for k in range(hi + 1):
                m.b[k * n + i] *= f


def transformation(m: Balanced, n: Int) -> List[Float64]:
    """T, n x n, with B = T^-1 A T: the scales on the diagonal, their rows put back where the permutation took them from."""
    var t = List[Float64](length=n * n, fill=0.0)
    for k in range(n):  # small-loop(one word per row)
        t[m.perm[k] * n + k] = m.scale[k]
    return t^
