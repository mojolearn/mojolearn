# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The subproblems of COBYQA (lane w787; optimize/cobyqa_body.mojo is the method): the two parts of its trust-region
step, after Byrd and Omojokun, and the steps that improve the interpolation set, as Ragonneau's thesis (2022, chapter 6)
and scipy/_external/cobyqa/subsolvers/{optim,geometry}.py state them, in float32. Every step begins at the best point:
the bounds lo <= 0 <= hi and the residuals are relative to it.

    normal_step      least |max(A d - b, 0)|^2 + |C d - e|^2 with |d| <= radius, lo <= d <= hi: conjugate gradients
                     over (d, slacks) on the space of the active constraints, then a turn on the region's border
    tangent_step     least g d + d H d / 2 with A d <= b, C d = 0, |d| <= radius, lo <= d <= hi: the same
    cauchy_step      large |g d + d H d / 2| along the bounded steepest direction, or its opposite
    line_step        the same along the lines to the interpolation points

THE ACTIVE SPACE is an orthonormal basis of the active constraints' normals (`span_add`: Gram and Schmidt's, each vector
orthogonalized twice; one that adds nothing to it to rounding is left out). The reference reads the complement from a
pivoted QR; what both use is the projection on it, `span_out`.

THE THRESHOLDS on a relative reduction are 1e-6 (1e-8 in float64), ten roundings of float32; a direction ends the
iteration when its slope is under 10 n roundings of min(1, |g|), where the reference has max(1, |g|): in float32 that
would leave a gradient of 1e-3 as it is. On the border the model's fall has the cross term t p H s once, as the
algebra gives it (`tangent_step`). No allocation, no module state: every vector is a part of the caller's scratch."""
from checks.numerics import _nd_add, _nd_sub, _nd_mul, _nd_div, _nd_inf
from optimize.linalg_body import PF, opt_abs, opt_clamp, opt_dot, opt_max, opt_min, opt_sqrt, opt_sum_sq

comptime _EPS = Float32(1.1920928955078125e-07)
comptime _SMALL = Float32(1e-6)
comptime _TINY = Float32(1.1754943508222875e-38)
comptime _SAMPLES = 20


@always_inline
def _norm(v: PF, n: Int) -> Float32:
    return opt_sqrt(opt_sum_sq(v, n))


@always_inline
def _halves(alpha: Float32, slope: Float32, curv: Float32) -> Float32:
    """alpha slope + alpha^2 curv / 2."""
    return _nd_mul(alpha, _nd_add(slope, _nd_mul(_nd_mul(Float32(0.5), alpha), curv)))


# ---------------------------------------------------------------- the active space


def span_add(basis: PF, count: Int, v: PF, n: Int) -> Int:
    """v joins the basis (`count` vectors of n words) where it is not in its span to rounding; v is used up. The new
    count."""
    if count >= n:
        return count
    var size = _norm(v, n)
    for _ in range(2):  # small-loop(twice is enough)
        for k in range(count):  # small-loop(over the basis)
            var b = basis.unsafe_offset(k * n)
            var c = opt_dot(b, v, n)
            for i in range(n):  # small-loop(over the words of one vector)
                v[unsafe_offset=i] = _nd_sub(v[unsafe_offset=i], _nd_mul(c, b[unsafe_offset=i]))
    var left = _norm(v, n)
    if not (left > _nd_mul(_nd_mul(Float32(10 * n), _EPS), size)):
        return count
    for i in range(n):  # small-loop(over the words of one vector)
        basis[unsafe_offset=count * n + i] = _nd_div(v[unsafe_offset=i], left)
    return count + 1


@always_inline
def span_out(basis: PF, count: Int, v: PF, n: Int, dst: PF):
    """dst = v without its part in the span."""
    for i in range(n):  # small-loop(over the words of one vector)
        dst[unsafe_offset=i] = v[unsafe_offset=i]
    for _ in range(2):  # small-loop(twice is enough)
        for k in range(count):  # small-loop(over the basis)
            var b = basis.unsafe_offset(k * n)
            var c = opt_dot(b, dst, n)
            for i in range(n):  # small-loop(over the words of one vector)
                dst[unsafe_offset=i] = _nd_sub(dst[unsafe_offset=i], _nd_mul(c, b[unsafe_offset=i]))


@always_inline
def _unit(v: PF, n: Int, i: Int):
    """v = the i-th unit vector of n words."""
    for j in range(n):  # small-loop(over the words of one vector)
        v[unsafe_offset=j] = Float32(0)
    v[unsafe_offset=i] = Float32(1)


# ---------------------------------------------------------------- the step sizes


def _to_region(step: PF, sd: PF, n: Int, radius: Float32) -> Float32:
    """The alpha >= 0 with |step + alpha sd| = radius; -1 where sd is 0 to rounding."""
    var along = opt_dot(step, sd, n)
    var sq = opt_sum_sq(sd, n)
    var room = _nd_sub(_nd_mul(radius, radius), opt_sum_sq(step, n))
    var root = opt_sqrt(opt_max(_nd_add(_nd_mul(along, along), _nd_mul(sq, room)), Float32(0)))
    if along <= Float32(0) and sq > _nd_mul(_TINY, opt_abs(_nd_sub(root, along))):
        return opt_max(_nd_div(_nd_sub(root, along), sq), Float32(0))
    var whole = _nd_add(root, along)
    if opt_abs(whole) > _nd_mul(_TINY, room):
        return opt_max(_nd_div(room, whole), Float32(0))
    return Float32(-1)


@always_inline
def _to_bound(x: Float32, bound: Float32, sd: Float32) -> Float32:
    """The alpha at which x + alpha sd meets the bound (below it for sd < 0), infinite when it moves away."""
    if not (opt_abs(bound) < _nd_inf()):
        return _nd_inf()
    return opt_max(_nd_div(_nd_sub(bound, x), sd), Float32(0))


def _bounds_reach(step: PF, sd: PF, lo: PF, hi: PF, free_lo: PF, free_hi: PF, n: Int, mut low: Float32,
                  mut high: Float32):
    """The least alphas at which a free bound is met, a lower one and an upper one."""
    low = _nd_inf()
    high = _nd_inf()
    for i in range(n):  # small-loop(over the variables)
        if sd[unsafe_offset=i] < Float32(0) and free_lo[unsafe_offset=i] != Float32(0):
            low = opt_min(low, _to_bound(step[unsafe_offset=i], lo[unsafe_offset=i], sd[unsafe_offset=i]))
        elif sd[unsafe_offset=i] > Float32(0) and free_hi[unsafe_offset=i] != Float32(0):
            high = opt_min(high, _to_bound(step[unsafe_offset=i], hi[unsafe_offset=i], sd[unsafe_offset=i]))


def _hold_bounds(step: PF, sd: PF, lo: PF, hi: PF, free_lo: PF, free_hi: PF, n: Int, alpha: Float32, from_: PF):
    """The bounds met at `alpha` from the step `from_` are active from now on, and the step stands on them."""
    for i in range(n):  # small-loop(over the variables)
        if sd[unsafe_offset=i] < Float32(0) and free_lo[unsafe_offset=i] != Float32(0) and _to_bound(from_[unsafe_offset=i], lo[unsafe_offset=i], sd[unsafe_offset=i]) <= alpha:
            step[unsafe_offset=i] = lo[unsafe_offset=i]
            free_lo[unsafe_offset=i] = Float32(0)
        elif sd[unsafe_offset=i] > Float32(0) and free_hi[unsafe_offset=i] != Float32(0) and _to_bound(from_[unsafe_offset=i], hi[unsafe_offset=i], sd[unsafe_offset=i]) <= alpha:
            step[unsafe_offset=i] = hi[unsafe_offset=i]
            free_hi[unsafe_offset=i] = Float32(0)


@always_inline
def _turn_reach(step: Float32, sd: Float32, dist: Float32) -> Float32:
    """The largest tan(theta / 2) <= 1 at which cos(theta) p + sin(theta) s is still `dist` from its bound or less, for
    a variable at p whose way toward the bound is `step` = +-p and `sd` = +-s."""
    var under = _nd_sub(_nd_mul(sd, sd), _nd_mul(dist, _nd_add(dist, _nd_mul(Float32(2), step))))
    if not (under > Float32(0)):
        return Float32(1)
    var v = _nd_add(opt_sqrt(under), sd)
    if v > _nd_mul(_TINY, dist):
        return opt_min(Float32(1), _nd_div(dist, v))
    return Float32(1)


@always_inline
def _sample(k: Int, count: Int, most: Float32) -> Float32:
    """The k-th of `count` tangents, equally spaced from most / count to most."""
    var first = _nd_div(most, Float32(count))
    if count < 2 or k == count - 1:
        return most
    return _nd_add(first, _nd_mul(Float32(k), _nd_div(_nd_sub(most, first), Float32(count - 1))))


@always_inline
def _samples(most: Float32) -> Int:
    return Int(_nd_mul(Float32(_SAMPLES - 3), most)) + 3


# ---------------------------------------------------------------- the normal step


@always_inline
def normal_scratch(n: Int, mu: Int, me: Int) -> Int:
    var nn = n + mu
    return nn * nn + 5 * nn + 5 * n + 4 * mu + me


def _normal_space(a: PF, mu: Int, n: Int, free_lo: PF, free_hi: PF, free_slack: PF, free_ub: PF, basis: PF,
                  v: PF) -> Int:
    """The active space over (d, slacks): a row A_i d - s_i = b_i, a slack at 0, a bound."""
    var nn = n + mu
    var count = 0
    for i in range(mu):  # small-loop(over the inequalities)
        if free_ub[unsafe_offset=i] == Float32(0):
            _unit(v, nn, n + i)
            v[unsafe_offset=n + i] = Float32(-1)
            for j in range(n):  # small-loop(over the variables)
                v[unsafe_offset=j] = a[unsafe_offset=i * n + j]
            count = span_add(basis, count, v, nn)
    for i in range(mu):  # small-loop(over the slacks)
        if free_slack[unsafe_offset=i] == Float32(0):
            _unit(v, nn, n + i)
            count = span_add(basis, count, v, nn)
    for i in range(n):  # small-loop(over the variables)
        if free_lo[unsafe_offset=i] == Float32(0) or free_hi[unsafe_offset=i] == Float32(0):
            _unit(v, nn, i)
            count = span_add(basis, count, v, nn)
    return count


@always_inline
def _missed(a: PF, b: PF, mu: Int, c: PF, e: PF, me: Int, d: PF, n: Int, g: PF, want: Bool) -> Float32:
    """(|max(A d - b, 0)|^2 + |C d - e|^2) / 2, and its gradient in d when wanted."""
    var acc = Float32(0)
    if want:
        for j in range(n):  # small-loop(over the variables)
            g[unsafe_offset=j] = Float32(0)
    for i in range(mu + me):  # small-loop(over the constraints)
        var row = a.unsafe_offset(i * n) if i < mu else c.unsafe_offset((i - mu) * n)
        var r = _nd_sub(opt_dot(row, d, n), b[unsafe_offset=i] if i < mu else e[unsafe_offset=i - mu])
        if i < mu:
            r = opt_max(r, Float32(0))
        acc = _nd_add(acc, _nd_mul(r, r))
        if want:
            for j in range(n):  # small-loop(over the variables)
                g[unsafe_offset=j] = _nd_add(g[unsafe_offset=j], _nd_mul(r, row[unsafe_offset=j]))
    return _nd_mul(Float32(0.5), acc)


def normal_step(a: PF, b: PF, mu: Int, c: PF, e: PF, me: Int, lo: PF, hi: PF, n: Int, radius: Float32, step: PF,
                ws: PF):
    """The step toward the constraints A d <= b (mu rows) and C d = e (me rows), into step."""
    for i in range(n):  # small-loop(over the variables)
        step[unsafe_offset=i] = Float32(0)
    if mu + me == 0:
        return
    var nn = n + mu
    var basis = ws
    var grad = basis.unsafe_offset(nn * nn)
    var sd = grad.unsafe_offset(nn)
    var hsd = sd.unsafe_offset(nn)
    var out_ = hsd.unsafe_offset(nn)
    var v = out_.unsafe_offset(nn)
    var free_lo = v.unsafe_offset(nn)
    var free_hi = free_lo.unsafe_offset(n)
    var base = free_hi.unsafe_offset(n)
    var tg = base.unsafe_offset(n)
    var probe = tg.unsafe_offset(n)
    var free_slack = probe.unsafe_offset(n)
    var free_ub = free_slack.unsafe_offset(mu)
    var resid = free_ub.unsafe_offset(mu)
    var rise = resid.unsafe_offset(mu)
    var ed = rise.unsafe_offset(mu)
    for j in range(n):  # small-loop(over the variables)
        var acc = Float32(0)
        for i in range(me):  # small-loop(over the equalities)
            acc = _nd_sub(acc, _nd_mul(c[unsafe_offset=i * n + j], e[unsafe_offset=i]))
        grad[unsafe_offset=j] = acc
        free_lo[unsafe_offset=j] = Float32(1.0) if lo[unsafe_offset=j] < Float32(0) or acc < Float32(0) else Float32(0.0)
        free_hi[unsafe_offset=j] = Float32(1.0) if hi[unsafe_offset=j] > Float32(0) or acc > Float32(0) else Float32(0.0)
    var slack_room = opt_sum_sq(e, me)
    for i in range(mu):  # small-loop(over the inequalities)
        var s = opt_max(Float32(0), -b[unsafe_offset=i])
        grad[unsafe_offset=n + i] = s
        slack_room = _nd_add(slack_room, _nd_mul(s, s))
        free_slack[unsafe_offset=i] = Float32(1.0) if b[unsafe_offset=i] < Float32(0) else Float32(0.0)
        free_ub[unsafe_offset=i] = Float32(1.0) if b[unsafe_offset=i] > Float32(0) or _nd_sub(opt_dot(a.unsafe_offset(i * n), grad, n), s) > Float32(0) else Float32(0.0)
        resid[unsafe_offset=i] = _nd_add(b[unsafe_offset=i], s)
    slack_room = opt_sqrt(slack_room)
    var active = _normal_space(a, mu, n, free_lo, free_hi, free_slack, free_ub, basis, v)
    span_out(basis, active, grad, nn, sd)
    for i in range(nn):  # small-loop(over the variables and slacks)
        sd[unsafe_offset=i] = -sd[unsafe_offset=i]
    var k = 0
    var won = Float32(0)
    var border = False
    for _ in range(20 * (nn + 1)):  # small-loop(a cap: each restart holds one constraint more)
        if k >= nn - active:
            break
        var slope = opt_dot(grad, sd, nn)
        if not (slope < _nd_mul(_nd_mul(Float32(-10 * n), _EPS), opt_min(Float32(1), _norm(grad, nn)))):
            break
        var tr = _to_region(step, sd, n, radius)
        if tr < Float32(0):
            tr = _nd_inf()
        var ts = _to_region(grad.unsafe_offset(n), sd.unsafe_offset(n), mu, slack_room)
        if ts >= Float32(0):
            tr = opt_min(tr, ts)
        if not (-_nd_mul(tr, slope) > _nd_mul(_SMALL, won)):
            break
        for i in range(me):  # small-loop(over the equalities)
            ed[unsafe_offset=i] = opt_dot(c.unsafe_offset(i * n), sd, n)
        for j in range(n):  # small-loop(over the variables)
            var acc = Float32(0)
            for i in range(me):  # small-loop(over the equalities)
                acc = _nd_add(acc, _nd_mul(c[unsafe_offset=i * n + j], ed[unsafe_offset=i]))
            hsd[unsafe_offset=j] = acc
        for i in range(mu):  # small-loop(over the slacks)
            hsd[unsafe_offset=n + i] = sd[unsafe_offset=n + i]
        var curv = opt_dot(sd, hsd, nn)
        var least = _nd_inf()
        if curv > _nd_mul(_TINY, opt_abs(slope)):
            least = opt_max(_nd_div(-slope, curv), Float32(0))
        var alpha = opt_min(tr, least)
        if not (alpha < _nd_inf()) or not (-_halves(alpha, slope, curv) > _nd_mul(_SMALL, won)):
            break
        var low = Float32(0)
        var high = Float32(0)
        _bounds_reach(step, sd, lo, hi, free_lo, free_hi, n, low, high)
        var slack = _nd_inf()
        var row = _nd_inf()
        for i in range(mu):  # small-loop(over the inequalities)
            if free_slack[unsafe_offset=i] != Float32(0) and sd[unsafe_offset=n + i] < Float32(0):
                slack = opt_min(slack, opt_max(_nd_div(-grad[unsafe_offset=n + i], sd[unsafe_offset=n + i]), Float32(0)))
            rise[unsafe_offset=i] = _nd_sub(opt_dot(a.unsafe_offset(i * n), sd, n), sd[unsafe_offset=n + i])
            if free_ub[unsafe_offset=i] != Float32(0) and rise[unsafe_offset=i] > _nd_mul(_TINY, opt_abs(resid[unsafe_offset=i])):
                row = opt_min(row, _nd_div(resid[unsafe_offset=i], rise[unsafe_offset=i]))
        var stop = opt_min(opt_min(opt_min(low, high), slack), row)
        alpha = opt_min(alpha, stop)
        for i in range(n):  # small-loop(over the variables)
            base[unsafe_offset=i] = step[unsafe_offset=i]
        if alpha > Float32(0):
            for i in range(n):  # small-loop(over the variables)
                step[unsafe_offset=i] = opt_clamp(_nd_add(step[unsafe_offset=i], _nd_mul(alpha, sd[unsafe_offset=i])), lo[unsafe_offset=i], hi[unsafe_offset=i])
            for i in range(mu):  # small-loop(over the inequalities)
                resid[unsafe_offset=i] = opt_max(Float32(0), _nd_sub(resid[unsafe_offset=i], _nd_mul(alpha, rise[unsafe_offset=i])))
            won = _nd_sub(won, _halves(alpha, slope, curv))
        var turned = alpha < opt_min(tr, stop)
        var slack_met = -1
        if not turned and alpha < tr and slack <= alpha and low > alpha and high > alpha:
            for i in range(mu):  # small-loop(over the slacks)
                if free_slack[unsafe_offset=i] != Float32(0) and sd[unsafe_offset=n + i] < Float32(0) and (
                        opt_max(_nd_div(-grad[unsafe_offset=n + i], sd[unsafe_offset=n + i]), Float32(0)) <= alpha):
                    slack_met = i
                    break
        for i in range(nn):  # small-loop(over the variables and slacks)
            grad[unsafe_offset=i] = _nd_add(grad[unsafe_offset=i], _nd_mul(alpha, hsd[unsafe_offset=i]))
        if turned:  # conjugate to the directions before
            span_out(basis, active, grad, nn, out_)
            var beta = _nd_div(opt_dot(out_, hsd, nn), curv)
            for i in range(nn):  # small-loop(over the variables and slacks)
                sd[unsafe_offset=i] = _nd_sub(_nd_mul(beta, sd[unsafe_offset=i]), out_[unsafe_offset=i])
            k += 1
            continue
        if low <= alpha or high <= alpha:
            _hold_bounds(step, sd, lo, hi, free_lo, free_hi, n, alpha, base)
        elif alpha < tr and slack_met >= 0:
            free_slack[unsafe_offset=slack_met] = Float32(0)
        elif alpha < tr:
            for i in range(mu):  # small-loop(over the inequalities)
                if free_ub[unsafe_offset=i] != Float32(0) and rise[unsafe_offset=i] > Float32(0) and resid[unsafe_offset=i] <= _nd_mul(
                        _nd_mul(Float32(4), _EPS), _nd_mul(alpha, rise[unsafe_offset=i])):
                    free_ub[unsafe_offset=i] = Float32(0)
        if not (alpha < tr):
            border = True
            break
        active = _normal_space(a, mu, n, free_lo, free_hi, free_slack, free_ub, basis, v)
        span_out(basis, active, grad, nn, sd)
        for i in range(nn):  # small-loop(over the variables and slacks)
            sd[unsafe_offset=i] = -sd[unsafe_offset=i]
        k = 0
    if not border:
        return
    # on the border: turn toward the steepest direction while the constraints are missed by less
    for i in range(n):  # small-loop(over the variables)
        base[unsafe_offset=i] = step[unsafe_offset=i]
        free_lo[unsafe_offset=i] = _nd_mul(free_lo[unsafe_offset=i], free_hi[unsafe_offset=i])  # 1: the variable is on no bound
    var before = _missed(a, b, mu, c, e, me, step, n, tg, True)
    var now = before
    for _ in range(n + 1):  # small-loop(each round holds one bound more, or is the last)
        var ss = Float32(0)
        var gg = Float32(0)
        var gs = Float32(0)
        for i in range(n):  # small-loop(over the variables)
            if free_lo[unsafe_offset=i] != Float32(0):
                ss = _nd_add(ss, _nd_mul(step[unsafe_offset=i], step[unsafe_offset=i]))
                gg = _nd_add(gg, _nd_mul(tg[unsafe_offset=i], tg[unsafe_offset=i]))
                gs = _nd_add(gs, _nd_mul(tg[unsafe_offset=i], step[unsafe_offset=i]))
        var fall = opt_sqrt(opt_max(_nd_sub(_nd_mul(ss, gg), _nd_mul(gs, gs)), Float32(0)))
        if not (fall > _nd_mul(_SMALL, won)) or not (fall > Float32(0)):
            break
        var most = Float32(1)
        for i in range(n):  # small-loop(over the variables)
            sd[unsafe_offset=i] = Float32(0)
            if free_lo[unsafe_offset=i] != Float32(0):
                sd[unsafe_offset=i] = _nd_div(_nd_sub(_nd_mul(gs, step[unsafe_offset=i]), _nd_mul(ss, tg[unsafe_offset=i])), fall)
                most = opt_min(most, _bound_turn(step[unsafe_offset=i], sd[unsafe_offset=i], lo[unsafe_offset=i], hi[unsafe_offset=i]))
        var count = _samples(most)
        var best = -1
        var best_miss = now
        for t in range(count):  # small-loop(over the angles tried)
            _turned(step, step, sd, free_lo, lo, hi, n, _sample(t, count, most), probe)
            var miss = _missed(a, b, mu, c, e, me, probe, n, tg, False)
            if miss < best_miss:
                best_miss = miss
                best = t
        if best < 0:
            break
        for i in range(n):  # small-loop(over the variables)
            out_[unsafe_offset=i] = step[unsafe_offset=i]
        _turned(out_, out_, sd, free_lo, lo, hi, n, _sample(best, count, most), step)
        won = _nd_add(won, _nd_sub(now, best_miss))
        now = _missed(a, b, mu, c, e, me, step, n, tg, True)
        if not (most < Float32(1)) or best != count - 1:
            break
        for i in range(n):  # small-loop(over the variables)
            if free_lo[unsafe_offset=i] != Float32(0) and _bound_turn(out_[unsafe_offset=i], sd[unsafe_offset=i], lo[unsafe_offset=i], hi[unsafe_offset=i]) <= most:
                step[unsafe_offset=i] = lo[unsafe_offset=i] if _nd_sub(step[unsafe_offset=i], lo[unsafe_offset=i]) < _nd_sub(hi[unsafe_offset=i], step[unsafe_offset=i]) else hi[unsafe_offset=i]
                free_lo[unsafe_offset=i] = Float32(0)
    if now > before:
        for i in range(n):  # small-loop(over the variables)
            step[unsafe_offset=i] = base[unsafe_offset=i]


@always_inline
def _bound_turn(p: Float32, s: Float32, lo: Float32, hi: Float32) -> Float32:
    """`_turn_reach` of a variable at p turning along s, over its two bounds."""
    var most = Float32(1)
    if lo > -_nd_inf():
        most = opt_min(most, _turn_reach(-p, -s, opt_max(_nd_sub(p, lo), Float32(0))))
    if hi < _nd_inf():
        most = opt_min(most, _turn_reach(p, s, opt_max(_nd_sub(hi, p), Float32(0))))
    return most


@always_inline
def _turned(step: PF, part: PF, sd: PF, free: PF, lo: PF, hi: PF, n: Int, t: Float32, dst: PF):
    """dst = step + (cos - 1) part + sin sd over the free variables, inside the bounds; t = tan(theta / 2)."""
    var sq = _nd_mul(t, t)
    var whole = _nd_add(Float32(1), sq)
    var sine = _nd_div(_nd_mul(Float32(2), t), whole)
    var less = _nd_div(_nd_mul(Float32(-2), sq), whole)  # cos - 1
    for i in range(n):  # small-loop(over the variables)
        dst[unsafe_offset=i] = step[unsafe_offset=i]
        if free[unsafe_offset=i] != Float32(0):
            var v = _nd_add(_nd_add(step[unsafe_offset=i], _nd_mul(less, part[unsafe_offset=i])), _nd_mul(sine, sd[unsafe_offset=i]))
            dst[unsafe_offset=i] = opt_clamp(v, lo[unsafe_offset=i], hi[unsafe_offset=i])


# ---------------------------------------------------------------- the tangential step


@always_inline
def tangent_scratch(n: Int, mu: Int) -> Int:
    return n * n + 11 * n + 4 * mu


def tangent_space(a: PF, mu: Int, c: PF, me: Int, n: Int, free_lo: PF, free_hi: PF, free_ub: PF, basis: PF, v: PF) -> Int:
    """The active space of the equalities, the active inequalities and the active bounds."""
    var count = 0
    for i in range(me + mu):  # small-loop(over the constraints)
        if i >= me and free_ub[unsafe_offset=i - me] != Float32(0):
            continue
        var row = c.unsafe_offset(i * n) if i < me else a.unsafe_offset((i - me) * n)
        for j in range(n):  # small-loop(over the variables)
            v[unsafe_offset=j] = row[unsafe_offset=j]
        count = span_add(basis, count, v, n)
    for i in range(n):  # small-loop(over the variables)
        if free_lo[unsafe_offset=i] == Float32(0) or free_hi[unsafe_offset=i] == Float32(0):
            _unit(v, n, i)
            count = span_add(basis, count, v, n)
    return count


@always_inline
def _times(h: PF, v: PF, n: Int, dst: PF):
    for i in range(n):  # small-loop(over the rows)
        dst[unsafe_offset=i] = opt_dot(h.unsafe_offset(i * n), v, n)


def tangent_step(g: PF, h: PF, a: PF, b: PF, mu: Int, c: PF, me: Int, lo: PF, hi: PF, n: Int, radius: Float32,
                 step: PF, ws: PF):
    """The step along the constraints A d <= b (b >= 0, mu rows) and C d = 0 (me rows) that lessens g d + d H d / 2."""
    var basis = ws
    var grad = basis.unsafe_offset(n * n)
    var sd = grad.unsafe_offset(n)
    var hsd = sd.unsafe_offset(n)
    var out_ = hsd.unsafe_offset(n)
    var v = out_.unsafe_offset(n)
    var free_lo = v.unsafe_offset(n)
    var free_hi = free_lo.unsafe_offset(n)
    var base = free_hi.unsafe_offset(n)
    var part = base.unsafe_offset(n)
    var hp = part.unsafe_offset(n)
    var before_ = hp.unsafe_offset(n)
    var free_ub = before_.unsafe_offset(n)
    var resid = free_ub.unsafe_offset(mu)
    var rise = resid.unsafe_offset(mu)
    var rise_part = rise.unsafe_offset(mu)
    for i in range(n):  # small-loop(over the variables)
        step[unsafe_offset=i] = Float32(0)
        grad[unsafe_offset=i] = g[unsafe_offset=i]
        free_lo[unsafe_offset=i] = Float32(1.0) if lo[unsafe_offset=i] < Float32(0) or g[unsafe_offset=i] < Float32(0) else Float32(0.0)
        free_hi[unsafe_offset=i] = Float32(1.0) if hi[unsafe_offset=i] > Float32(0) or g[unsafe_offset=i] > Float32(0) else Float32(0.0)
    for i in range(mu):  # small-loop(over the inequalities)
        resid[unsafe_offset=i] = b[unsafe_offset=i]
        free_ub[unsafe_offset=i] = Float32(1.0) if b[unsafe_offset=i] > Float32(0) or opt_dot(a.unsafe_offset(i * n), g, n) > Float32(0) else Float32(0.0)
    if not (radius > Float32(0)):
        return
    var active = tangent_space(a, mu, c, me, n, free_lo, free_hi, free_ub, basis, v)
    span_out(basis, active, grad, n, sd)
    for i in range(n):  # small-loop(over the variables)
        sd[unsafe_offset=i] = -sd[unsafe_offset=i]
    var k = 0
    var won = Float32(0)
    var border = False
    for _ in range(20 * (n + 1)):  # small-loop(a cap: each restart holds one constraint more)
        if k >= n - active:
            break
        var slope = opt_dot(grad, sd, n)
        if not (slope < _nd_mul(_nd_mul(Float32(-10 * n), _EPS), opt_min(Float32(1), _norm(grad, n)))):
            break
        var tr = _to_region(step, sd, n, radius)
        if tr < Float32(0) or not (-_nd_mul(tr, slope) > _nd_mul(_SMALL, won)):
            break
        _times(h, sd, n, hsd)
        var curv = opt_dot(sd, hsd, n)
        var least = _nd_inf()
        if curv > _nd_mul(_TINY, opt_abs(slope)):
            least = opt_max(_nd_div(-slope, curv), Float32(0))
        var alpha = opt_min(tr, least)
        if not (-_halves(alpha, slope, curv) > _nd_mul(_SMALL, won)):
            break
        var low = Float32(0)
        var high = Float32(0)
        _bounds_reach(step, sd, lo, hi, free_lo, free_hi, n, low, high)
        var row = _nd_inf()
        for i in range(mu):  # small-loop(over the inequalities)
            rise[unsafe_offset=i] = opt_dot(a.unsafe_offset(i * n), sd, n)
            if free_ub[unsafe_offset=i] != Float32(0) and rise[unsafe_offset=i] > _nd_mul(_TINY, opt_abs(resid[unsafe_offset=i])):
                row = opt_min(row, _nd_div(resid[unsafe_offset=i], rise[unsafe_offset=i]))
        var stop = opt_min(opt_min(low, high), row)
        alpha = opt_min(alpha, stop)
        for i in range(n):  # small-loop(over the variables)
            base[unsafe_offset=i] = step[unsafe_offset=i]
        if alpha > Float32(0):
            for i in range(n):  # small-loop(over the variables)
                step[unsafe_offset=i] = opt_clamp(_nd_add(step[unsafe_offset=i], _nd_mul(alpha, sd[unsafe_offset=i])), lo[unsafe_offset=i], hi[unsafe_offset=i])
                grad[unsafe_offset=i] = _nd_add(grad[unsafe_offset=i], _nd_mul(alpha, hsd[unsafe_offset=i]))
            for i in range(mu):  # small-loop(over the inequalities)
                resid[unsafe_offset=i] = opt_max(Float32(0), _nd_sub(resid[unsafe_offset=i], _nd_mul(alpha, rise[unsafe_offset=i])))
            won = _nd_sub(won, _halves(alpha, slope, curv))
        if alpha < opt_min(tr, stop):  # conjugate to the directions before
            span_out(basis, active, grad, n, out_)
            var beta = _nd_div(opt_dot(out_, hsd, n), curv)
            for i in range(n):  # small-loop(over the variables)
                sd[unsafe_offset=i] = _nd_sub(_nd_mul(beta, sd[unsafe_offset=i]), out_[unsafe_offset=i])
            k += 1
            continue
        if low <= alpha or high <= alpha:
            _hold_bounds(step, sd, lo, hi, free_lo, free_hi, n, alpha, base)
        if row <= alpha:
            for i in range(mu):  # small-loop(over the inequalities)
                if free_ub[unsafe_offset=i] != Float32(0) and rise[unsafe_offset=i] > Float32(0) and resid[unsafe_offset=i] <= _nd_mul(
                        _nd_mul(Float32(4), _EPS), _nd_mul(alpha, rise[unsafe_offset=i])):
                    free_ub[unsafe_offset=i] = Float32(0)
        active = tangent_space(a, mu, c, me, n, free_lo, free_hi, free_ub, basis, v)
        if not (alpha < tr):
            border = True
            break
        span_out(basis, active, grad, n, sd)
        for i in range(n):  # small-loop(over the variables)
            sd[unsafe_offset=i] = -sd[unsafe_offset=i]
        k = 0
    if not border:
        return
    # on the border: turn in the plane of the step and the gradient, both inside the free space
    for i in range(n):  # small-loop(over the variables)
        base[unsafe_offset=i] = step[unsafe_offset=i]
        v[unsafe_offset=i] = Float32(1)
    _times(h, step, n, hp)
    var first = _nd_add(opt_dot(g, step, n), _nd_mul(Float32(0.5), opt_dot(step, hp, n)))
    for _ in range(n + mu + 1):  # small-loop(each round holds one constraint more, or is the last)
        if active >= n:
            break
        span_out(basis, active, step, n, part)
        span_out(basis, active, grad, n, out_)
        var ss = opt_sum_sq(part, n)
        var gg = opt_sum_sq(out_, n)
        var gs = opt_dot(out_, part, n)
        var fall = opt_sqrt(opt_max(_nd_sub(_nd_mul(ss, gg), _nd_mul(gs, gs)), Float32(0)))
        if not (fall > _nd_mul(_SMALL, won)) or not (fall > Float32(0)):
            break
        var most = Float32(1)
        for i in range(n):  # small-loop(over the variables)
            sd[unsafe_offset=i] = _nd_div(_nd_sub(_nd_mul(gs, part[unsafe_offset=i]), _nd_mul(ss, out_[unsafe_offset=i])), fall)
            most = opt_min(most, _part_turn(step[unsafe_offset=i], part[unsafe_offset=i], sd[unsafe_offset=i], lo[unsafe_offset=i], hi[unsafe_offset=i], free_lo[unsafe_offset=i], free_hi[unsafe_offset=i]))
        for i in range(mu):  # small-loop(over the inequalities)
            rise[unsafe_offset=i] = opt_dot(a.unsafe_offset(i * n), sd, n)
            rise_part[unsafe_offset=i] = opt_dot(a.unsafe_offset(i * n), part, n)
            if free_ub[unsafe_offset=i] != Float32(0):
                most = opt_min(most, _turn_reach(rise_part[unsafe_offset=i], rise[unsafe_offset=i], resid[unsafe_offset=i]))
        _times(h, part, n, hp)
        _times(h, sd, n, hsd)
        var cp = opt_dot(part, hp, n)
        var cs = opt_dot(sd, hsd, n)
        var cx = opt_dot(part, hsd, n)
        var count = _samples(most)
        var best = -1
        var best_gain = Float32(0)
        for t in range(count):  # small-loop(over the angles tried)
            var tan_ = _sample(t, count, most)
            var sine = _nd_div(_nd_mul(Float32(2), tan_), _nd_add(Float32(1), _nd_mul(tan_, tan_)))
            # the model's fall: sin (t gs + fall - sin (t^2 cp / 2 - t cx + cs / 2)), as cos - 1 = -t sin; the linear
            # part's Hessian term, step H - g, is in the gradient
            var bend = _nd_sub(_nd_mul(_nd_mul(Float32(0.5), _nd_mul(tan_, tan_)), cp), _nd_mul(tan_, cx))
            bend = _nd_add(bend, _nd_mul(Float32(0.5), cs))
            var gain = _nd_mul(sine, _nd_sub(_nd_add(_nd_mul(gs, tan_), fall), _nd_mul(sine, bend)))
            if gain > best_gain:
                best_gain = gain
                best = t
        if best < 0:
            break
        var tan_ = _sample(best, count, most)
        for i in range(n):  # small-loop(over the variables)
            before_[unsafe_offset=i] = step[unsafe_offset=i]
        _turned(before_, part, sd, v, lo, hi, n, tan_, step)
        var whole = _nd_add(Float32(1), _nd_mul(tan_, tan_))
        var sine = _nd_div(_nd_mul(Float32(2), tan_), whole)
        var less = _nd_div(_nd_mul(Float32(-2), _nd_mul(tan_, tan_)), whole)
        for i in range(n):  # small-loop(over the variables)
            grad[unsafe_offset=i] = _nd_add(grad[unsafe_offset=i], _nd_add(_nd_mul(less, hp[unsafe_offset=i]), _nd_mul(sine, hsd[unsafe_offset=i])))
        won = _nd_add(won, best_gain)
        if not (most < Float32(1)) or best != count - 1:
            break
        for i in range(n):  # small-loop(over the variables)
            if _part_turn(before_[unsafe_offset=i], part[unsafe_offset=i], sd[unsafe_offset=i], lo[unsafe_offset=i], hi[unsafe_offset=i], free_lo[unsafe_offset=i], free_hi[unsafe_offset=i]) <= most:
                if _nd_sub(step[unsafe_offset=i], lo[unsafe_offset=i]) < _nd_sub(hi[unsafe_offset=i], step[unsafe_offset=i]):
                    step[unsafe_offset=i] = lo[unsafe_offset=i]
                    free_lo[unsafe_offset=i] = Float32(0)
                else:
                    step[unsafe_offset=i] = hi[unsafe_offset=i]
                    free_hi[unsafe_offset=i] = Float32(0)
        for i in range(mu):  # small-loop(over the inequalities)
            if free_ub[unsafe_offset=i] != Float32(0) and _turn_reach(rise_part[unsafe_offset=i], rise[unsafe_offset=i], resid[unsafe_offset=i]) <= most:
                free_ub[unsafe_offset=i] = Float32(0)
            var gone = _nd_add(_nd_mul(less, rise_part[unsafe_offset=i]), _nd_mul(sine, rise[unsafe_offset=i]))
            resid[unsafe_offset=i] = opt_max(Float32(0), _nd_sub(resid[unsafe_offset=i], gone))
        active = tangent_space(a, mu, c, me, n, free_lo, free_hi, free_ub, basis, out_)
    _times(h, step, n, hp)
    if _nd_add(opt_dot(g, step, n), _nd_mul(Float32(0.5), opt_dot(step, hp, n))) > first:
        for i in range(n):  # small-loop(over the variables)
            step[unsafe_offset=i] = base[unsafe_offset=i]


@always_inline
def _part_turn(p: Float32, part: Float32, s: Float32, lo: Float32, hi: Float32, free_lo: Float32,
               free_hi: Float32) -> Float32:
    """`_turn_reach` of a variable at p whose free part is `part`, over its free bounds."""
    var most = Float32(1)
    if free_lo != Float32(0) and lo > -_nd_inf():
        most = opt_min(most, _turn_reach(-part, -s, opt_max(_nd_sub(p, lo), Float32(0))))
    if free_hi != Float32(0) and hi < _nd_inf():
        most = opt_min(most, _turn_reach(part, s, opt_max(_nd_sub(hi, p), Float32(0))))
    return most


# ---------------------------------------------------------------- the steps for the geometry


trait StepCurve:
    """d H d of the quadratic a geometry step maximizes."""

    def curve(self, d: PF) -> Float32:
        ...


def _cauchy[C: StepCurve](model: C, g: PF, sign: Float32, lo: PF, hi: PF, n: Int, radius: Float32, step: PF,
                          free: PF) -> Float32:
    """The step that raises sign (g d + d H d / 2) along the bounded steepest direction; what it raises it by."""
    var over = False
    for i in range(n):  # small-loop(over the variables)
        var gi = _nd_mul(sign, g[unsafe_offset=i])
        step[unsafe_offset=i] = Float32(0)
        free[unsafe_offset=i] = Float32(0)
        if (lo[unsafe_offset=i] < Float32(0) and gi < Float32(0)) or (hi[unsafe_offset=i] > Float32(0) and gi > Float32(0)):
            step[unsafe_offset=i] = lo[unsafe_offset=i] if gi < Float32(0) else hi[unsafe_offset=i]
            free[unsafe_offset=i] = Float32(1)
            over = over or not (opt_abs(step[unsafe_offset=i]) <= radius)
    over = over or _norm(step, n) > radius
    if over:
        for _ in range(n + 1):  # small-loop(each round holds one variable more, or is the last)
            var gg = Float32(0)
            var held = Float32(0)
            for i in range(n):  # small-loop(over the variables)
                if free[unsafe_offset=i] != Float32(0):
                    gg = _nd_add(gg, _nd_mul(g[unsafe_offset=i], g[unsafe_offset=i]))
                else:
                    held = _nd_add(held, _nd_mul(step[unsafe_offset=i], step[unsafe_offset=i]))
            var room = opt_sqrt(opt_max(_nd_sub(_nd_mul(radius, radius), held), Float32(0)))
            var size = opt_sqrt(gg)
            if not (size > _nd_mul(_TINY, room)):
                break
            var mu = _nd_mul(sign, _nd_div(room, size))
            var met = False
            for i in range(n):  # small-loop(over the variables)
                if free[unsafe_offset=i] == Float32(0):
                    continue
                step[unsafe_offset=i] = _nd_mul(mu, g[unsafe_offset=i])
                if step[unsafe_offset=i] < lo[unsafe_offset=i] or step[unsafe_offset=i] > hi[unsafe_offset=i]:
                    step[unsafe_offset=i] = lo[unsafe_offset=i] if step[unsafe_offset=i] < lo[unsafe_offset=i] else hi[unsafe_offset=i]
                    free[unsafe_offset=i] = Float32(0)
                    met = True
            if not met:
                break
    var slope = _nd_mul(sign, opt_dot(g, step, n))
    if not (slope >= Float32(0)):
        for i in range(n):  # small-loop(over the variables)
            step[unsafe_offset=i] = Float32(0)
        return Float32(0)
    var size = _norm(step, n)
    var alpha = Float32(0)
    if size > _nd_mul(_TINY, radius):
        alpha = _nd_div(radius, size)
    var curv = _nd_mul(sign, model.curve(step))
    if curv < _nd_mul(-_TINY, slope):
        alpha = opt_min(alpha, opt_max(_nd_div(-slope, curv), Float32(0)))
    for i in range(n):  # small-loop(over the variables)
        if step[unsafe_offset=i] < Float32(0) and lo[unsafe_offset=i] > -_nd_inf():
            alpha = opt_min(alpha, _nd_div(lo[unsafe_offset=i], step[unsafe_offset=i]))
        elif step[unsafe_offset=i] > Float32(0) and hi[unsafe_offset=i] < _nd_inf():
            alpha = opt_min(alpha, _nd_div(hi[unsafe_offset=i], step[unsafe_offset=i]))
    for i in range(n):  # small-loop(over the variables)
        step[unsafe_offset=i] = opt_clamp(_nd_mul(alpha, step[unsafe_offset=i]), lo[unsafe_offset=i], hi[unsafe_offset=i])
    return _halves(alpha, slope, curv)


def cauchy_step[C: StepCurve](model: C, g: PF, lo: PF, hi: PF, n: Int, radius: Float32, step: PF, ws: PF):
    """The better of the two Cauchy steps of |g d + d H d / 2|; ws 2 n words."""
    var up = _cauchy[C](model, g, Float32(1), lo, hi, n, radius, step, ws.unsafe_offset(n))
    var down = _cauchy[C](model, g, Float32(-1), lo, hi, n, radius, ws, ws.unsafe_offset(n))
    if opt_abs(down) > opt_abs(up):
        for i in range(n):  # small-loop(over the variables)
            step[unsafe_offset=i] = ws[unsafe_offset=i]


def line_step[C: StepCurve](model: C, g: PF, xpt: PF, points: Int, centre: Int, lo: PF, hi: PF, n: Int,
                            radius: Float32, step: PF, line: PF):
    """The largest |g d + d H d / 2| along the lines from point `centre` to the others, both ways; `line` n words."""
    var best = Float32(0)
    for i in range(n):  # small-loop(over the variables)
        step[unsafe_offset=i] = Float32(0)
    for k in range(points):  # small-loop(over the interpolation points)
        if k == centre:
            continue
        for i in range(n):  # small-loop(over the variables)
            line[unsafe_offset=i] = _nd_sub(xpt[unsafe_offset=k * n + i], xpt[unsafe_offset=centre * n + i])
        var size = _norm(line, n)
        if not (size > _nd_mul(_TINY, radius)):
            continue
        var ahead = _nd_div(radius, size)
        var back = ahead
        for i in range(n):  # small-loop(over the variables)
            if line[unsafe_offset=i] > Float32(0):
                ahead = opt_min(ahead, _nd_div(hi[unsafe_offset=i], line[unsafe_offset=i]))
                back = opt_min(back, _nd_div(-lo[unsafe_offset=i], line[unsafe_offset=i]))
            elif line[unsafe_offset=i] < Float32(0):
                ahead = opt_min(ahead, _nd_div(lo[unsafe_offset=i], line[unsafe_offset=i]))
                back = opt_min(back, _nd_div(-hi[unsafe_offset=i], line[unsafe_offset=i]))
        ahead = opt_max(ahead, Float32(0))
        back = -opt_max(back, Float32(0))
        var slope = opt_dot(g, line, n)
        var curv = model.curve(line)
        var turn = _nd_inf()
        if opt_abs(curv) > _nd_mul(_TINY, opt_abs(slope)):
            turn = _nd_div(-slope, curv)  # where the parabola has its extremum
        for way in range(2):  # small-loop(ahead, back)
            var alpha = ahead if way == 0 else back
            var value = opt_abs(_halves(alpha, slope, curv))
            var inside = turn > Float32(0) and turn < ahead if way == 0 else turn < Float32(0) and turn > back
            if inside and opt_abs(_halves(turn, slope, curv)) > value:
                alpha = turn
                value = opt_abs(_halves(turn, slope, curv))
            if value > best:
                best = value
                for i in range(n):  # small-loop(over the variables)
                    step[unsafe_offset=i] = opt_clamp(_nd_mul(alpha, line[unsafe_offset=i]), lo[unsafe_offset=i], hi[unsafe_offset=i])
