# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE COVARIANCES of the guides of variational inference: the low-rank one's inverse, and the Laplace approximation's.

LOW RANK. Sigma = W W' + D^2, r columns in W. With M = I + W' D^-2 W, an r x r matrix that is at least the identity:
  Sigma^-1 W = D^-2 W M^-1 =: B,     (Sigma^-1)_ii = (1 - w_i . B_i) / d_i^2,     log det Sigma = 2 sum log d_i + log det M,
  a = Sigma^-1 x = D^-2 x - B (W' D^-2 x).
No matrix of the size of Sigma is formed.

LAPLACE. The scale is the lower triangle L with L L' = P^-1, P minus the Hessian at the mode. With J the matrix that turns
the order of the rows and Q = J P J = R R' its Cholesky factorization, P = U U' for the upper triangle U = J R J, so L is
the inverse of the lower triangle U': one factorization, a launch a column, and one substitution, a thread a column; P^-1
itself is never formed. A pivot that is not positive (the mode is no maximum) is kept as NaN, which the call refuses.

One function a launch, a unit's own words written by no other; sums in ascending order. No allocation, no state."""
from bayes.common import F32P, add, div, lg, mul, qnan, sq, sub
from core.step_run import StepInts
from optimize.difference_reach import difference_reach
from optimize.linalg_body import opt_cholesky, opt_cholesky_solve, opt_dot, opt_dot_strided, opt_norm2
from vi.words import (
    GK_FULL, GK_NORMAL, IP, VO_AV, VO_BW, VO_C, VO_DG, VO_GU, VO_H, VO_M, VO_OUT, VO_PJ, VO_QV, VO_TRIL, VO_U, VS_D, VS_KIND, VS_RANK,
    tri_place, vs,
)

#: the share of optimize/difference_reach.mojo for the float32 gradients of a loss: 2^-6
comptime VI_APART = Float32(0.015625)


@always_inline
def _own_scale(i: Int, spec: IP, w: F32P) -> Float32:
    """d_i of the low-rank guide."""
    var nd = vs(spec, VS_D)
    return w[unsafe_offset=vs(spec, VO_C) + nd + nd * vs(spec, VS_RANK) + i]


@always_inline
def _factor_row(i: Int, spec: IP, w: F32P) -> F32P:
    """Row i of W."""
    return w.unsafe_offset(vs(spec, VO_C) + vs(spec, VS_D) + i * vs(spec, VS_RANK))


@always_inline
def gram_cell(t: Int, spec: IP, w: F32P):
    """ST_LR_GRAM. Entry (a, b) of M."""
    var r = vs(spec, VS_RANK)
    var a = t // r
    var b = t - a * r
    var total = Float32(0)
    for i in range(vs(spec, VS_D)):  # the rows of W
        var row = _factor_row(i, spec, w)
        var d = _own_scale(i, spec, w)
        total = add(total, mul(div(row[unsafe_offset=a], d), div(row[unsafe_offset=b], d)))
    w[unsafe_offset=vs(spec, VO_M) + t] = add(total, Float32(1)) if a == b else total


@always_inline
def gram_factor_cell(spec: IP, w: F32P):
    """ST_LR_FACTOR. M's Cholesky factor in its place, and behind it half of log det Sigma, which every particle's density takes. M is at
    least the identity: a pivot that is not positive is a NaN's."""
    var r = vs(spec, VS_RANK)
    var m = w.unsafe_offset(vs(spec, VO_M))
    if not opt_cholesky(m, r):
        for k in range(r):  # small-loop(the diagonal)
            m[unsafe_offset=k * r + k] = qnan()
    var logs = Float32(0)
    for i in range(vs(spec, VS_D)):  # the rows of W
        logs = add(logs, lg(_own_scale(i, spec, w)))
    for k in range(r):  # small-loop(the rank)
        logs = add(logs, lg(m[unsafe_offset=k * r + k]))
    m[unsafe_offset=r * r] = logs


@always_inline
def inverse_row_cell(i: Int, spec: IP, w: F32P):
    """ST_LR_ROW. Row i of B and the diagonal of Sigma^-1."""
    var r = vs(spec, VS_RANK)
    var row = _factor_row(i, spec, w)
    var d = _own_scale(i, spec, w)
    var square = mul(d, d)
    var b = w.unsafe_offset(vs(spec, VO_BW) + i * r)
    for k in range(r):  # small-loop(the rank)
        b[unsafe_offset=k] = div(row[unsafe_offset=k], square)
    opt_cholesky_solve(w.unsafe_offset(vs(spec, VO_M)), r, b)
    w[unsafe_offset=vs(spec, VO_DG) + i] = div(sub(Float32(1), opt_dot(row, b, r)), square)


@always_inline
def _apart(s: Int, i: Int, spec: IP, w: F32P) -> Float32:
    """x_i = u_i - loc_i of particle s."""
    return sub(w[unsafe_offset=vs(spec, VO_U) + s * vs(spec, VS_D) + i], w[unsafe_offset=vs(spec, VO_C) + i])


@always_inline
def project_cell(t: Int, spec: IP, w: F32P):
    """ST_LR_PROJECT. Number k of W' D^-2 x of particle s."""
    var r = vs(spec, VS_RANK)
    var s = t // r
    var k = t - s * r
    var total = Float32(0)
    for i in range(vs(spec, VS_D)):  # the rows of W
        var d = _own_scale(i, spec, w)
        total = add(total, mul(_factor_row(i, spec, w)[unsafe_offset=k], div(_apart(s, i, spec, w), mul(d, d))))
    w[unsafe_offset=vs(spec, VO_PJ) + t] = total


@always_inline
def solve_cell(t: Int, spec: IP, w: F32P):
    """ST_LR_SOLVE. Number i of a = Sigma^-1 x of particle s."""
    var nd = vs(spec, VS_D)
    var r = vs(spec, VS_RANK)
    var s = t // nd
    var i = t - s * nd
    var d = _own_scale(i, spec, w)
    var first = div(_apart(s, i, spec, w), mul(d, d))
    var rest = opt_dot(w.unsafe_offset(vs(spec, VO_BW) + i * r), w.unsafe_offset(vs(spec, VO_PJ) + s * r), r)
    w[unsafe_offset=vs(spec, VO_AV) + t] = sub(first, rest)


@always_inline
def turn_cell(t: Int, spec: IP, w: F32P):
    """ST_LR_TURN. Number k of W' a of particle s."""
    var nd = vs(spec, VS_D)
    var r = vs(spec, VS_RANK)
    var s = t // r
    var k = t - s * r
    w[unsafe_offset=vs(spec, VO_QV) + t] = opt_dot_strided(w.unsafe_offset(vs(spec, VO_C) + nd + k), r, w.unsafe_offset(vs(spec, VO_AV) + s * nd), nd)


@always_inline
def low_rank_density(s: Int, spec: IP, w: F32P) -> Float32:
    """-(x . a + log det Sigma) / 2 of particle s: log q but for the constant."""
    var nd = vs(spec, VS_D)
    var r = vs(spec, VS_RANK)
    var square = Float32(0)
    for i in range(nd):  # the particle's numbers
        square = add(square, mul(_apart(s, i, spec, w), w[unsafe_offset=vs(spec, VO_AV) + s * nd + i]))
    return sub(Float32(0), add(mul(Float32(0.5), square), w[unsafe_offset=vs(spec, VO_M) + r * r]))


@always_inline
def deviation_cell(i: Int, spec: IP, w: F32P):
    """ST_DEVIATION. The standard deviation of the unconstrained number i under the guide."""
    var nd = vs(spec, VS_D)
    var kind = vs(spec, VS_KIND)
    var made: Float32
    if kind == GK_NORMAL:
        made = w[unsafe_offset=vs(spec, VO_C) + nd + i]
    elif kind == GK_FULL:
        made = opt_norm2(w.unsafe_offset(vs(spec, VO_C) + nd + tri_place(i, 0)), i + 1)
    else:
        var r = vs(spec, VS_RANK)
        var row = _factor_row(i, spec, w)
        var d = _own_scale(i, spec, w)
        made = sq(add(opt_dot(row, row, r), mul(d, d)))
    w[unsafe_offset=vs(spec, VO_DG) + i] = made


# ---------------------------------------------------------------- the Laplace approximation


@always_inline
def nudge_cell(t: Int, q: StepInts, spec: IP, w: F32P):
    """ST_NUDGE. Points 2 j and 2 j + 1 are the mode (VO_C) with its number j moved up and down by 2^-6 of its size, at least of 1."""
    var nd = vs(spec, VS_D)
    var s = t // nd
    var i = t - s * nd
    var v = w[unsafe_offset=vs(spec, VO_C) + i]
    if i == s // 2:
        var step = difference_reach[DType.float32](VI_APART, v)
        v = add(v, step) if s % 2 == 0 else sub(v, step)
    w[unsafe_offset=vs(spec, VO_U) + t] = v


@always_inline
def _difference(i: Int, j: Int, spec: IP, w: F32P) -> Float32:
    """The change of gradient number i over that of number j, between the two points beside the mode."""
    var nd = vs(spec, VS_D)
    var gu = w.unsafe_offset(vs(spec, VO_GU) + 2 * j * nd)
    var u = w.unsafe_offset(vs(spec, VO_U) + 2 * j * nd)
    return div(sub(gu[unsafe_offset=i], gu[unsafe_offset=nd + i]), sub(u[unsafe_offset=j], u[unsafe_offset=nd + j]))


@always_inline
def differ_cell(t: Int, spec: IP, w: F32P):
    """ST_DIFFER. Entry (i, j) of minus the Hessian by the differences of the exact gradient, the mean of its two places."""
    var nd = vs(spec, VS_D)
    var i = t // nd
    var j = t - i * nd
    var both = add(_difference(i, j, spec, w), _difference(j, i, spec, w)) if i <= j else add(_difference(j, i, spec, w), _difference(i, j, spec, w))
    w[unsafe_offset=vs(spec, VO_H) + t] = mul(Float32(-0.5), both)


@always_inline
def _turned(i: Int, j: Int, nd: Int) -> Int:
    """The place in P of entry (i, j) of Q = J P J."""
    return (nd - 1 - i) * nd + nd - 1 - j


@always_inline
def pivot_cell(q: StepInts, spec: IP, w: F32P):
    """ST_PIVOT. The diagonal of column a0 of R, in Q's place."""
    var nd = vs(spec, VS_D)
    var c = q.a0
    var h = w.unsafe_offset(vs(spec, VO_H))
    var left = h[unsafe_offset=_turned(c, c, nd)]
    for k in range(c):  # the columns before
        var v = h[unsafe_offset=_turned(c, k, nd)]
        left = sub(left, mul(v, v))
    h[unsafe_offset=_turned(c, c, nd)] = sq(left) if left > Float32(0) else qnan()


@always_inline
def column_cell(t: Int, q: StepInts, spec: IP, w: F32P):
    """ST_COLUMN. Row a0 + 1 + t of column a0 of R."""
    var nd = vs(spec, VS_D)
    var c = q.a0
    var i = c + 1 + t
    var h = w.unsafe_offset(vs(spec, VO_H))
    var left = h[unsafe_offset=_turned(i, c, nd)]
    for k in range(c):  # the columns before
        left = sub(left, mul(h[unsafe_offset=_turned(i, k, nd)], h[unsafe_offset=_turned(c, k, nd)]))
    h[unsafe_offset=_turned(i, c, nd)] = div(left, h[unsafe_offset=_turned(c, c, nd)])


@always_inline
def triangle_cell(c: Int, spec: IP, w: F32P):
    """ST_TRIANGLE. Column c of L, the inverse of T = U': T_ij = R at (nd - 1 - j, nd - 1 - i), which stands at P's place (j, i)."""
    var nd = vs(spec, VS_D)
    var h = w.unsafe_offset(vs(spec, VO_H))
    var l = w.unsafe_offset(vs(spec, VO_TRIL))
    l[unsafe_offset=tri_place(c, c)] = div(Float32(1), h[unsafe_offset=c * nd + c])
    for i in range(c + 1, nd):  # the rows below
        var total = Float32(0)
        for k in range(c, i):  # the rows solved
            total = add(total, mul(h[unsafe_offset=k * nd + i], l[unsafe_offset=tri_place(k, c)]))
        l[unsafe_offset=tri_place(i, c)] = div(sub(Float32(0), total), h[unsafe_offset=i * nd + i])


@always_inline
def laplace_out_cell(t: Int, spec: IP, w: F32P):
    """ST_LAPLACE_OUT. Parameter t of the approximation: the mode, then the scale's triangle."""
    var nd = vs(spec, VS_D)
    w[unsafe_offset=vs(spec, VO_OUT) + t] = (w[unsafe_offset=vs(spec, VO_C) + t] if t < nd
                                             else w[unsafe_offset=vs(spec, VO_TRIL) + t - nd])
