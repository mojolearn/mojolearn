# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE HESSIAN KEPT BY A QUASI-NEWTON FORMULA inside a unit (scipy's hess=BFGS(...) and hess=SR1(...)), written ONCE (lane
w829, 2026-12-24: moved out of optimize/trust_constr_body.mojo, lane w813) for the four methods that read one: trust-constr
(trust_constr_body.mojo QUASI), and Newton-CG, trust-ncg and trust-krylov (min_methods_body.mojo and trust_body.mojo, HOW_KEPT).
float32, a unit's own words; optimize/quasi_newton_run.mojo has the same rule for one float64 matrix of a caller's own iteration.

  kept_unit     B = a multiple of the unit matrix: scipy's `initialize`, the unit matrix until the first update
  kept_update   scipy's `HessianUpdateStrategy.update(delta_x, delta_grad)` (_hessian_update_strategy.py)
  kept_learn    WHERE it is made, scipy's `ScalarFunction._update_x`: at every point the objective is evaluated at, a line
                search's trial and a step that is not taken too, by the change since the point before it (lane w835)
  kept_times    B v

The settings `qs` are KF_LEN words (optimize/words.mojo KF_*), then init_scale's n x n matrix where KF_FORM is 2.
Module state: none."""
from checks.numerics import _nd_add, _nd_div, _nd_inf, _nd_mul, _nd_sub
from optimize.linalg_body import PF, opt_abs, opt_dot, opt_sqrt
from optimize.words import KF_DAMP, KF_FORM, KF_LEAST, KF_LEN, KF_SCALE, KF_SR1


@always_inline
def kept_times(B: PF, v: PF, n: Int, dst: PF):
    for i in range(n):  # small-loop(over the rows)
        dst[unsafe_offset=i] = opt_dot(B.unsafe_offset(i * n), v, n)


@always_inline
def kept_unit(B: PF, n: Int, by: Float32):
    for i in range(n):  # small-loop(over the rows)
        for j in range(n):  # small-loop(over one row)
            B[unsafe_offset=i * n + j] = by if i == j else Float32(0)


@always_inline
def _add_outer(B: PF, n: Int, u: PF, w: PF, by: Float32):
    """B + by (u w' + w u') / 2, symmetric to the bit."""
    for i in range(n):  # small-loop(over the rows)
        for j in range(i + 1):  # small-loop(over one row up to the diagonal: its entry and the mirrored one take one word)
            var cross = _nd_add(_nd_mul(u[unsafe_offset=i], w[unsafe_offset=j]), _nd_mul(w[unsafe_offset=i], u[unsafe_offset=j]))
            var more = _nd_mul(by, _nd_mul(Float32(0.5), cross))
            B[unsafe_offset=i * n + j] = _nd_add(B[unsafe_offset=i * n + j], more)
            if j < i:
                B[unsafe_offset=j * n + i] = _nd_add(B[unsafe_offset=j * n + i], more)


@always_inline
def _guess(dx: PF, dg: PF, n: Int) -> Float32:
    """scipy's `_auto_scale` of a Hessian: y'y / |y's|, 1 where that is no number."""
    var yy = opt_dot(dg, dg, n)
    var ys = opt_abs(opt_dot(dg, dx, n))
    if ys == Float32(0) or yy == Float32(0) or opt_dot(dx, dx, n) == Float32(0):
        return Float32(1)
    return _nd_div(yy, ys)


@always_inline
def kept_update(B: PF, n: Int, dx: PF, dg: PF, qs: PF, mw: PF, mut first: Bool):
    """The update by BFGS or SR1. dg is written over; mw: n words; `first`: no update was made yet."""
    var still = True
    var linear = True
    for j in range(n):  # small-loop(over the variables)
        still = still and dx[unsafe_offset=j] == Float32(0)
        linear = linear and dg[unsafe_offset=j] == Float32(0)
    if still or linear:
        return
    if not (opt_dot(dg, dg, n) < _nd_inf()):  # a trial point past float32's range teaches nothing
        return
    if first:
        if qs[unsafe_offset=KF_FORM] == Float32(2):
            for k in range(n * n):  # small-loop(over the matrix)
                B[unsafe_offset=k] = qs[unsafe_offset=KF_LEN + k]
        else:
            kept_unit(B, n, qs[unsafe_offset=KF_SCALE] if qs[unsafe_offset=KF_FORM] == Float32(1) else _guess(dx, dg, n))
        first = False
    kept_times(B, dx, n, mw)
    if qs[unsafe_offset=KF_SR1] != Float32(0):
        for j in range(n):  # small-loop(over the variables)
            dg[unsafe_offset=j] = _nd_sub(dg[unsafe_offset=j], mw[unsafe_offset=j])
        var below = opt_dot(dx, dg, n)
        var sizes = _nd_mul(opt_sqrt(opt_dot(dx, dx, n)), opt_sqrt(opt_dot(dg, dg, n)))
        if not (opt_abs(below) <= _nd_mul(qs[unsafe_offset=KF_LEAST], sizes)):
            _add_outer(B, n, dg, dg, _nd_div(Float32(1), below))
        return
    var wz = opt_dot(dx, dg, n)
    var wbw = opt_dot(mw, dx, n)
    if not (wbw > Float32(0)):  # a matrix that rounding made indefinite begins anew
        kept_unit(B, n, _guess(dx, dg, n))
        kept_times(B, dx, n, mw)
        wbw = opt_dot(mw, dx, n)
    if wz <= _nd_mul(qs[unsafe_offset=KF_LEAST], wbw):
        if qs[unsafe_offset=KF_DAMP] == Float32(0):
            return
        var share = _nd_div(_nd_sub(Float32(1), qs[unsafe_offset=KF_LEAST]), _nd_sub(Float32(1), _nd_div(wz, wbw)))
        for j in range(n):  # small-loop(over the variables)
            dg[unsafe_offset=j] = _nd_add(_nd_mul(share, dg[unsafe_offset=j]), _nd_mul(_nd_sub(Float32(1), share), mw[unsafe_offset=j]))
        wz = opt_dot(dx, dg, n)
    _add_outer(B, n, dg, dg, _nd_div(Float32(1), wz))
    _add_outer(B, n, mw, mw, _nd_div(Float32(-1), wbw))


@always_inline
def kept_point(last: PF, x: PF, g: PF, n: Int):
    """`last` (2 n words): the point the objective was evaluated at last, x, and its gradient g."""
    for j in range(n):  # small-loop(over the variables)
        last[unsafe_offset=j] = x[unsafe_offset=j]
        last[unsafe_offset=n + j] = g[unsafe_offset=j]


@always_inline
def kept_learn(B: PF, n: Int, last: PF, x: PF, g: PF, qs: PF, mw: PF, mut first: Bool):
    """The update at the point x of gradient g, by the change since `last`, which x then is. mw: n words."""
    for j in range(n):  # small-loop(over the variables)
        last[unsafe_offset=j] = _nd_sub(x[unsafe_offset=j], last[unsafe_offset=j])
        last[unsafe_offset=n + j] = _nd_sub(g[unsafe_offset=j], last[unsafe_offset=n + j])
    kept_update(B, n, last, last.unsafe_offset(n), qs, mw, first)
    kept_point(last, x, g, n)
