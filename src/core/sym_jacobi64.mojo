# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SMALL SYMMETRIC EIGENPROBLEM IN FLOAT64, WRITTEN ONCE (lane w886, 2026-12-25; docs/plans/SCIENTIFIC_COMPOSITION.md
part (e)): cyclic Jacobi rotations by rows (Golub and Van Loan 8.5). The rotation that zeroes a_pq stood in four places:
CSP (signal/csp.mojo), the goodness-of-fit tests and the multivariate laws (x_prep/stats_goodness.mojo), NLME's covariance
step and the affine orientation of an image header; the last two were whole solvers over a host list and call
`sym_jacobi64`. `linalg.eigh` is float32 and blocked, for a matrix of data (x_decomp/); these are a model's few parameters.

  theta = (a_qq - a_pp) / (2 a_pq), t = sign(theta) / (|theta| + sqrt(theta^2 + 1)), c = 1 / sqrt(t^2 + 1), s = t c

No launch, no allocation, no state."""
from core.d64_words import D64, D64_ONE, D64_TWO, D64_ZERO, dabs, dadd, ddiv, dlt, dmul, dneg, dsqrt, dsub, dv, dw
from checks.numerics import identical_mul64


@always_inline
def dsym_rotation(app: D64, aqq: D64, apq: D64) -> SIMD[DType.uint64, 2]:
    """(c, s) of the rotation that zeroes a_pq, which is not 0: columns p and q become c x_p - s x_q and s x_p + c x_q."""
    var theta = ddiv(dsub(aqq, app), dmul(D64_TWO, apq))
    var t = ddiv(D64_ONE, dadd(dabs(theta), dsqrt(dadd(dmul(theta, theta), D64_ONE))))
    if dlt(theta, D64_ZERO):
        t = dneg(t)
    var c = ddiv(D64_ONE, dsqrt(dadd(dmul(t, t), D64_ONE)))
    return SIMD[DType.uint64, 2](c, dmul(t, c))


def sym_jacobi64(mut a: List[Float64], n: Int, mut v: List[Float64], sweeps: Int, least: Float64):
    """The symmetric n x n matrix `a` (row-major) made diagonal in place, its eigenvalues then on the diagonal in no order.
    `v`: the identity on entry, and its columns the eigenvectors after; an empty list where they are not wanted. At most
    `sweeps` sweeps, until the squares above the diagonal sum to no more than `least`."""
    var vectors = len(v) > 0
    for _ in range(sweeps):  # small-loop(the sweeps: a handful in practice)
        var off = 0.0
        for p in range(n):  # small-loop(the upper triangle)
            for q in range(p + 1, n):  # small-loop(the upper triangle)
                off += identical_mul64(a[p * n + q], a[p * n + q])
        if off <= least:
            return
        for p in range(n - 1):  # small-loop(the pairs, by row)
            for q in range(p + 1, n):  # small-loop(the pairs, by column)
                var apq = a[p * n + q]
                if apq == 0.0:
                    continue
                var turn = dsym_rotation(dw(a[p * n + p]), dw(a[q * n + q]), dw(apq))
                var c = dv(turn[0])
                var s = dv(turn[1])
                for k in range(n):  # small-loop(the columns p and q)
                    var x = a[k * n + p]
                    var y = a[k * n + q]
                    a[k * n + p] = identical_mul64(c, x) - identical_mul64(s, y)
                    a[k * n + q] = identical_mul64(s, x) + identical_mul64(c, y)
                for k in range(n):  # small-loop(then the rows p and q)
                    var x = a[p * n + k]
                    var y = a[q * n + k]
                    a[p * n + k] = identical_mul64(c, x) - identical_mul64(s, y)
                    a[q * n + k] = identical_mul64(s, x) + identical_mul64(c, y)
                a[p * n + q] = 0.0
                a[q * n + p] = 0.0
                if vectors:
                    for k in range(n):  # small-loop(the vectors' columns p and q)
                        var x = v[k * n + p]
                        var y = v[k * n + q]
                        v[k * n + p] = identical_mul64(c, x) - identical_mul64(s, y)
                        v[k * n + q] = identical_mul64(s, x) + identical_mul64(c, y)
