# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SUFFICIENT STATISTICS of a linear regression for a Gibbs run (lane w1395): made once a run from the n rows, so that a
sweep over the c = p (+ 1) coefficients reads c^2 words and no row (bayes/models.mojo MODEL_GRAM, which states the block's
words and the density read from them). Three steps in order, each one body that a host task and a device thread run:

  gram_sums       one item an entry: G = A'A (its lower triangle, written to both) and A'y, A the columns of X and the
                  intercept's ones
  gram_reference  one item: the reference point t, the solution of (G + D) t = A'y, D the priors' precisions (the posterior's
                  mean at sigma = 1), by the tree's small Cholesky and its solves (pmx/words.mojo, optimize/linalg_body.mojo);
                  0 where float32 finds no factor. ANY t gives the same density: it only decides how much cancels
  gram_pull       one item an entry: A'e and e'e for e = y - A t

THE COST: (c^2 / 2 + 2 c) n + c n p operations and c^3 / 3, once a run, over c^2 / 2 + 2 c items. Sums over rows fold row i
into partial i mod 4 (bayes/common.mojo). Module state: none.
"""
from bayes.common import F32P, add, div, dot4, finite, fold4, mul, sub, zerov
from bayes.models import ModelView
from optimize.linalg_body import opt_backward_solve
from pmx.words import pmx_cholesky, pmx_forward_solve


@always_inline
def gram_coefs(p: Int, intercept: Bool) -> Int:
    """The coefficients a run's statistics are over: the columns and the intercept."""
    return p + (1 if intercept else 0)


@always_inline
def gram_sum_items(c: Int) -> Int:
    """The items of `gram_sums`: the lower triangle's entries, then A'y's."""
    return c * (c + 1) // 2 + c


@always_inline
def _entry(x: F32P, p: Int, i: Int, j: Int) -> Float32:
    """Row i, column j of A: X's own, or the intercept's 1."""
    return x[unsafe_offset=i * p + j] if j < p else Float32(1.0)


@always_inline
def gram_sums(m: ModelView, block: F32P, item: Int):
    """Item `item` of the sums over the rows (module note). A'y is left where the reference point will be."""
    var p = m.p
    var c = gram_coefs(p, m.intercept)
    var x = m.a.unsafe_origin_cast[MutAnyOrigin]()
    var y = m.b.unsafe_origin_cast[MutAnyOrigin]()
    var pairs = c * (c + 1) // 2
    var j = item
    var k = 0
    if item < pairs:  # entry (k, j) of the lower triangle, row by row
        while j > k:  # small-loop(the triangle's rows before the item's)
            k += 1
            j -= k
    else:
        j = item - pairs
    var p0 = Float32(0.0)
    var p1 = Float32(0.0)
    var p2 = Float32(0.0)
    var p3 = Float32(0.0)
    for i in range(m.n):  # the rows, folded in order
        var other = _entry(x, p, i, k) if item < pairs else y[unsafe_offset=i]
        var term = mul(_entry(x, p, i, j), other)
        var lane = i - (i // 4) * 4
        if lane == 0:
            p0 = add(p0, term)
        elif lane == 1:
            p1 = add(p1, term)
        elif lane == 2:
            p2 = add(p2, term)
        else:
            p3 = add(p3, term)
    var total = fold4(p0, p1, p2, p3)
    if item < pairs:
        block[unsafe_offset=k * c + j] = total
        block[unsafe_offset=j * c + k] = total
    else:
        block[unsafe_offset=c * c + j] = total


@always_inline
def gram_reference(m: ModelView, block: F32P):
    """The reference point from the sums (module note)."""
    var c = gram_coefs(m.p, m.intercept)
    var point = block.unsafe_offset(c * c)
    var root = point.unsafe_offset(2 * c + 1)
    for i in range(c):
        for j in range(i + 1):
            root[unsafe_offset=i * c + j] = block[unsafe_offset=i * c + j]
        var s = m.s1 if i == m.p else m.s0
        root[unsafe_offset=i * c + i] = add(root[unsafe_offset=i * c + i], div(Float32(1.0), mul(s, s)))
    var ok = pmx_cholesky(root, c, c)
    if ok:
        pmx_forward_solve(root, c, c, point)
        opt_backward_solve(root, c, point)
        for i in range(c):
            ok = ok and finite(point[unsafe_offset=i])
    if not ok:
        zerov(point, c)


@always_inline
def gram_pull(m: ModelView, block: F32P, item: Int):
    """Entry `item` of A'e, or e'e for item c (module note)."""
    var p = m.p
    var c = gram_coefs(p, m.intercept)
    var x = m.a.unsafe_origin_cast[MutAnyOrigin]()
    var y = m.b.unsafe_origin_cast[MutAnyOrigin]()
    var point = block.unsafe_offset(c * c)
    var shift = point[unsafe_offset=p] if m.intercept else Float32(0.0)
    var p0 = Float32(0.0)
    var p1 = Float32(0.0)
    var p2 = Float32(0.0)
    var p3 = Float32(0.0)
    for i in range(m.n):  # the rows, folded in order
        var e = sub(y[unsafe_offset=i], add(dot4(x.unsafe_offset(i * p), point, p), shift))
        var term = mul(e, _entry(x, p, i, item) if item < c else e)
        var lane = i - (i // 4) * 4
        if lane == 0:
            p0 = add(p0, term)
        elif lane == 1:
            p1 = add(p1, term)
        elif lane == 2:
            p2 = add(p2, term)
        else:
            p3 = add(p3, term)
    point[unsafe_offset=c + item] = fold4(p0, p1, p2, p3)
