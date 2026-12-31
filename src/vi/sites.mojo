# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE MAPS FROM THE REAL LINE TO A SITE'S SUPPORT, one body for every column: x = T(u) with log |dT/du|, the pull of a
gradient from x to u, the push of a direction from u to x, and the pull's own derivative along a direction, which the
Laplace approximation's Hessian takes. s = sigmoid.

  real       x = u
  positive   x = exp u                                               log|J| = sum u
  unit       x = s(u)                                                sum log s(u) + log s(-u)
  interval   x = a + (b - a) s(u)                                    the same, + log(b - a) each
  ordered    x_0 = u_0, x_k = x_(k-1) + exp u_k                      sum of u_k, k >= 1
  simplex    z_k = s(u_k - log(K - 1 - k)), x_k = z_k R_k,           sum log z_k + (K - 1 - k) log(1 - z_k)
             R_0 = 1, R_(k+1) = R_k - x_k, x_(K-1) = R_(K-1)         (K numbers of x from K - 1 of u)

log s(v) = -softplus(-v). float32, a fixed sequence of seam operations (bayes/common.mojo); a site is one thread's, in
ascending order. No allocation, no state."""
from bayes.common import F32P, add, div, ex, lg, mul, sigm, sofp, sub
from vi.words import SUP_INTERVAL, SUP_ORDERED, SUP_POSITIVE, SUP_REAL, SUP_SIMPLEX, SUP_UNIT

comptime _ONE = Float32(1)
comptime _TWO = Float32(2)


@always_inline
def _log_halves(v: Float32) -> Float32:
    """log s(v) + log s(-v)."""
    return sub(Float32(0), add(sofp(v), sofp(sub(Float32(0), v))))


@always_inline
def _stick(u: Float32, left: Int) -> Float32:
    """The argument of a simplex's share, `left` = K - 1 - k shares after it."""
    return sub(u, lg(Float32(left)))


@always_inline
def site_map(support: Int, nu: Int, lower: Float32, upper: Float32, u: F32P, x: F32P) -> Float32:
    """x of u; answers log |dT/du|."""
    var total = Float32(0)
    if support == SUP_ORDERED:
        var last = Float32(0)
        for k in range(nu):  # the site's numbers: each from the one before
            var v = u[unsafe_offset=k]
            if k == 0:
                last = v
            else:
                last = add(last, ex(v))
                total = add(total, v)
            x[unsafe_offset=k] = last
        return total
    if support == SUP_SIMPLEX:
        var rest = _ONE
        for k in range(nu):  # the shares: each of what the ones before left
            var v = _stick(u[unsafe_offset=k], nu - k)
            var share = mul(sigm(v), rest)
            x[unsafe_offset=k] = share
            rest = sub(rest, share)
            total = sub(total, add(sofp(sub(Float32(0), v)), mul(Float32(nu - k), sofp(v))))
        x[unsafe_offset=nu] = rest
        return total
    var width = sub(upper, lower)
    var log_width = lg(width) if support == SUP_INTERVAL else Float32(0)
    for k in range(nu):  # the site's numbers
        var v = u[unsafe_offset=k]
        if support == SUP_REAL:
            x[unsafe_offset=k] = v
        elif support == SUP_POSITIVE:
            x[unsafe_offset=k] = ex(v)
            total = add(total, v)
        elif support == SUP_UNIT:
            x[unsafe_offset=k] = sigm(v)
            total = add(total, _log_halves(v))
        else:
            x[unsafe_offset=k] = add(lower, mul(width, sigm(v)))
            total = add(total, add(log_width, _log_halves(v)))
    return total


@always_inline
def site_pull(support: Int, nu: Int, lower: Float32, upper: Float32, u: F32P, x: F32P, gx: F32P, gu: F32P, jacobian: Bool):
    """gu = J' gx, and with `jacobian` the gradient of log |J| added."""
    if support == SUP_ORDERED:
        var after = Float32(0)
        for back in range(nu):  # the site's numbers, the last first
            var k = nu - 1 - back
            after = add(after, gx[unsafe_offset=k])
            var g = after
            if k > 0:
                g = mul(ex(u[unsafe_offset=k]), after)
                if jacobian:
                    g = add(g, _ONE)
            gu[unsafe_offset=k] = g
        return
    if support == SUP_SIMPLEX:
        var after = gx[unsafe_offset=nu]
        var rest = x[unsafe_offset=nu]
        for back in range(nu):  # the shares, the last first
            var k = nu - 1 - back
            var z = sigm(_stick(u[unsafe_offset=k], nu - k))
            rest = add(rest, x[unsafe_offset=k])
            var g = mul(mul(rest, sub(gx[unsafe_offset=k], after)), mul(z, sub(_ONE, z)))
            after = add(mul(gx[unsafe_offset=k], z), mul(after, sub(_ONE, z)))
            if jacobian:
                g = add(g, sub(sub(_ONE, z), mul(Float32(nu - k), z)))
            gu[unsafe_offset=k] = g
        return
    for k in range(nu):  # the site's numbers
        var g = gx[unsafe_offset=k]
        if support == SUP_POSITIVE:
            g = mul(g, x[unsafe_offset=k])
            if jacobian:
                g = add(g, _ONE)
        elif support != SUP_REAL:
            var s = x[unsafe_offset=k] if support == SUP_UNIT else sigm(u[unsafe_offset=k])
            g = mul(g, mul(s, sub(_ONE, s)))
            if support == SUP_INTERVAL:
                g = mul(g, sub(upper, lower))
            if jacobian:
                g = add(g, sub(_ONE, mul(_TWO, s)))
        gu[unsafe_offset=k] = g


@always_inline
def site_push(support: Int, nu: Int, lower: Float32, upper: Float32, u: F32P, x: F32P, v: F32P, dx: F32P):
    """dx = J v."""
    if support == SUP_ORDERED:
        var last = Float32(0)
        for k in range(nu):  # the site's numbers
            var step = v[unsafe_offset=k] if k == 0 else mul(ex(u[unsafe_offset=k]), v[unsafe_offset=k])
            last = add(last, step)
            dx[unsafe_offset=k] = last
        return
    if support == SUP_SIMPLEX:
        var rest = _ONE
        var moved = Float32(0)
        for k in range(nu):  # the shares
            var z = sigm(_stick(u[unsafe_offset=k], nu - k))
            var dz = mul(mul(z, sub(_ONE, z)), v[unsafe_offset=k])
            var d = add(mul(dz, rest), mul(z, moved))
            dx[unsafe_offset=k] = d
            rest = sub(rest, x[unsafe_offset=k])
            moved = sub(moved, d)
        dx[unsafe_offset=nu] = moved
        return
    for k in range(nu):  # the site's numbers
        var d = v[unsafe_offset=k]
        if support == SUP_POSITIVE:
            d = mul(d, x[unsafe_offset=k])
        elif support != SUP_REAL:
            var s = x[unsafe_offset=k] if support == SUP_UNIT else sigm(u[unsafe_offset=k])
            d = mul(d, mul(s, sub(_ONE, s)))
            if support == SUP_INTERVAL:
                d = mul(d, sub(upper, lower))
        dx[unsafe_offset=k] = d


@always_inline
def site_bend(support: Int, nu: Int, lower: Float32, upper: Float32, u: F32P, x: F32P, gx: F32P, v: F32P, dx: F32P, dst: F32P,
              jacobian: Bool):
    """dst += the derivative of `site_pull`'s answer along v with gx held: (dJ/du v)' gx, and with `jacobian` that of log
    |J|'s gradient. dx = J v (`site_push`)."""
    if support == SUP_REAL:
        return
    if support == SUP_ORDERED:
        var after = Float32(0)
        for back in range(nu - 1):  # the site's numbers but the first, the last first
            var k = nu - 1 - back
            after = add(after, gx[unsafe_offset=k])
            dst[unsafe_offset=k] = add(dst[unsafe_offset=k], mul(mul(ex(u[unsafe_offset=k]), after), v[unsafe_offset=k]))
        return
    if support == SUP_SIMPLEX:
        var after = gx[unsafe_offset=nu]
        var turned = Float32(0)
        var rest = x[unsafe_offset=nu]
        var moved = dx[unsafe_offset=nu]
        for back in range(nu):  # the shares, the last first
            var k = nu - 1 - back
            var z = sigm(_stick(u[unsafe_offset=k], nu - k))
            var slope = mul(z, sub(_ONE, z))
            var dz = mul(slope, v[unsafe_offset=k])
            rest = add(rest, x[unsafe_offset=k])
            moved = add(moved, dx[unsafe_offset=k])
            var gap = sub(gx[unsafe_offset=k], after)
            var bar = mul(rest, gap)
            var bar_moved = sub(mul(moved, gap), mul(rest, turned))
            var d = add(mul(bar_moved, slope), mul(bar, mul(sub(_ONE, mul(_TWO, z)), dz)))
            if jacobian:
                d = sub(d, mul(Float32(nu - k + 1), dz))
            dst[unsafe_offset=k] = add(dst[unsafe_offset=k], d)
            turned = add(mul(dz, gap), mul(turned, sub(_ONE, z)))
            after = add(mul(gx[unsafe_offset=k], z), mul(after, sub(_ONE, z)))
        return
    for k in range(nu):  # the site's numbers
        var d: Float32
        if support == SUP_POSITIVE:
            d = mul(gx[unsafe_offset=k], x[unsafe_offset=k])
        else:
            var s = x[unsafe_offset=k] if support == SUP_UNIT else sigm(u[unsafe_offset=k])
            var slope = mul(s, sub(_ONE, s))
            d = mul(gx[unsafe_offset=k], mul(slope, sub(_ONE, mul(_TWO, s))))
            if support == SUP_INTERVAL:
                d = mul(d, sub(upper, lower))
            if jacobian:
                d = sub(d, mul(_TWO, slope))
        dst[unsafe_offset=k] = add(dst[unsafe_offset=k], mul(d, v[unsafe_offset=k]))


def site_unmap(support: Int, nu: Int, lower: Float32, upper: Float32, x: List[Float32], at: Int, mut u: List[Float32]) -> Bool:
    """The numbers u whose x these are, behind `u`; False where x lies outside the support, or on its edge. Host, once a call (a
    start the caller gave)."""
    if support == SUP_SIMPLEX:
        var rest = _ONE
        for k in range(nu):  # small-loop(a site's numbers, once a call)
            var share = x[at + k]
            if not (share > Float32(0)) or not (share < rest):
                return False
            u.append(add(sub(lg(share), lg(sub(rest, share))), lg(Float32(nu - k))))
            rest = sub(rest, share)
        var gap = sub(rest, x[at + nu])
        return gap < Float32(1e-4) and gap > Float32(-1e-4)
    for k in range(nu):  # small-loop(a site's numbers, once a call)
        var v = x[at + k]
        if not (sub(v, v) == Float32(0)):
            return False
        if support == SUP_REAL or (support == SUP_ORDERED and k == 0):
            u.append(v)
        elif support == SUP_POSITIVE:
            if not (v > Float32(0)):
                return False
            u.append(lg(v))
        elif support == SUP_ORDERED:
            if not (v > x[at + k - 1]):
                return False
            u.append(lg(sub(v, x[at + k - 1])))
        else:
            var s = v if support == SUP_UNIT else div(sub(v, lower), sub(upper, lower))
            if not (s > Float32(0)) or not (s < _ONE):
                return False
            u.append(sub(lg(s), lg(sub(_ONE, s))))
    return True
