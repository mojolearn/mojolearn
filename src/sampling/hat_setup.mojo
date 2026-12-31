# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE SETUPS OF THE REJECTION SAMPLERS.

TRANSFORMED DENSITY REJECTION (W. Hoermann, ACM TOMS 21 (1995), 182; W. Gilks, P. Wild, Applied Statistics 41 (1992), 337): where T(f)
is concave, T(f) = -1 / sqrt(f) or log f, each tangent of it lies above it, so the tangents at the construction points give a hat h over f,
one interval a point, cut where neighbouring tangents meet. The squeeze of an interval is s h with s the smaller of f / h at its two
ends. While the squeezes hold less than max_squeeze_hat_ratio of the hat, every interval that loses more than its share of what is lost
gets a new point at its end farther from the point of contact (derandomized adaptive rejection sampling).

RATIO OF UNIFORMS (A. Kinderman, J. Monahan, ACM TOMS 3 (1977), 257): (u, v) uniform where u^2 <= f(v / u + c) has v / u + c of the
density f. SIMPLE RATIO OF UNIFORMS (J. Leydold, ACM TOMS 27 (2001), 66): for a density with -1 / sqrt(f) concave the region lies in
u <= sqrt(f(m)), |v| <= A / sqrt(f(m)), m the mode and A the area under f; with F(m) known, in half of it.

Host code over the intervals, a few tens and at most 4,096: a round's 50 operations an interval are 2^18 there, a quarter of what
repays a second core (core/host_predict_threads.mojo HOST_MIN_TASK_WORK). The density is asked at all of a round's points at once, on the column.
No state."""
from core.d64_words import D64_NEG_INF, dlog
from sampling.body import hat_area, hat_height
from sampling.density import ASK_PDF, Density
from sampling.reach import mode_of, reach_of
from sampling.real import Real, larger, real, smaller, whole
from sampling.words import (
    T_A, T_AREA, T_B, T_C, T_COUNT, T_D, T_FORM, T_GUIDE, T_HEAD, T_HIGH, T_KIND, T_LOW, T_MAGIC, TABLE_HAT, TABLE_MAGIC, TABLE_RATIO,
)

comptime _MOST = 4096
comptime _ROUNDS = 200
#: how far f may stand above a tangent before T(f) is called not concave: the rounding of a law's differenced slope (sampling/density.mojo)
comptime _ABOVE = Float64(1.0000001)


struct _Hat(Movable):
    """The intervals of a hat: the points of contact with T(f) and its slope there, then the ends, areas and shares."""
    var p: List[Real]
    var t: List[Real]
    var s: List[Real]
    var ends: List[Real]
    var areas: List[Real]
    var shares: List[Real]

    def __init__(out self):
        self.p = List[Real]()
        self.t = List[Real]()
        self.s = List[Real]()
        self.ends = List[Real]()
        self.areas = List[Real]()
        self.shares = List[Real]()

    def add(mut self, form: Int, x: Real, f: Real, d: Real) -> Bool:
        """One more point of contact, in its place; False where the density gives no tangent or the point is there."""
        if not (f > real(0.0) and f.finite() and d.finite()):
            return False
        var t = Real(dlog(f.w)) if form != 0 else -(real(1.0) / f.root())
        var s = d / f if form != 0 else d / (real(2.0) * f * f.root())
        if not (t.finite() and s.finite()):
            return False
        var at = 0
        while at < len(self.p) and self.p[at] < x:  # small-loop(the points)
            at += 1
        if at < len(self.p) and not (x < self.p[at]):
            return False
        self.p.insert(at, x)
        self.t.insert(at, t)
        self.s.insert(at, s)
        return True

    def height(self, form: Int, k: Int, x: Real) -> Real:
        """The tangent of interval k at x."""
        if not x.finite():
            return Real(D64_NEG_INF)
        return self.t[k] + self.s[k] * (x - self.p[k])


def _share(form: Int, f: Real, y: Real) -> Real:
    """f over the hat, 0 where the tangent is minus infinity."""
    if not y.finite():
        return real(0.0)
    return f / Real(hat_height(form, y.w))


def _measured(mut hat: _Hat, mut f: Density, form: Int, low: Real, high: Real) raises -> List[Real]:
    """The ends, areas and shares of the intervals; the points still wanted where a tangent does not bound the density."""
    var n = len(hat.p)
    var wanted = List[Real]()
    hat.ends = List[Real]()
    hat.areas = List[Real]()
    hat.shares = List[Real]()
    hat.ends.append(low)
    for k in range(n - 1):  # driver-loop: over a hat's intervals
        var width = hat.p[k + 1] - hat.p[k]
        var fall = hat.s[k] - hat.s[k + 1]
        var x = hat.p[k] + width * real(0.5)
        if fall > (hat.s[k].size() + hat.s[k + 1].size()) * real(1e-9):
            x = hat.p[k] + (hat.t[k + 1] - hat.t[k] - hat.s[k + 1] * width) / fall
        elif fall < -(hat.s[k].size() + hat.s[k + 1].size()) * real(1e-6):
            raise Error("UNURANError: " + f.where + ": the density is not T-concave between " + String(hat.p[k].value()) + " and "
                        + String(hat.p[k + 1].value()) + ": its transform turns upwards there")
        hat.ends.append(smaller(larger(x, hat.p[k]), hat.p[k + 1]))
    hat.ends.append(high)
    # a tangent must fall toward an end without limit, and of -1 / sqrt(f) stay below 0
    if not low.finite() and not (hat.s[0] > real(0.0)):
        wanted.append(hat.p[0] - larger((hat.p[n - 1] - hat.p[0]), larger(hat.p[0].size(), real(1.0)) * real(0.0625)))
    if not high.finite() and not (hat.s[n - 1] < real(0.0)):
        wanted.append(hat.p[n - 1] + larger((hat.p[n - 1] - hat.p[0]), larger(hat.p[n - 1].size(), real(1.0)) * real(0.0625)))
    if form == 0:
        for k in range(n):  # driver-loop: over a hat's intervals
            for side in range(2):  # small-loop(its ends)
                var x = hat.ends[k + side]
                if x.finite() and not (hat.height(form, k, x) < real(0.0)):
                    wanted.append(hat.p[k] + (x - hat.p[k]) * real(0.5))
    if len(wanted) > 0:
        return wanted^
    var points = List[Real]()
    for k in range(n + 1):  # driver-loop: over a hat's ends
        points.append(hat.ends[k] if hat.ends[k].finite() else hat.p[0])
    var v = f.values(ASK_PDF, points)
    for k in range(n):  # driver-loop: over a hat's intervals
        var share = real(1.0)
        for side in range(2):  # small-loop(its ends)
            var y = hat.height(form, k, hat.ends[k + side])
            var own = _share(form, v[k + side] if hat.ends[k + side].finite() else real(0.0), y)
            if own > real(_ABOVE):
                raise Error("UNURANError: " + f.where + ": the density is not T-concave: it stands above its tangent at "
                            + String(hat.ends[k + side].value()) + " (dpdf may not be its derivative)")
            share = own if own < share else share
        hat.shares.append(larger(share, real(0.0)))
        hat.areas.append(Real(hat_area(form, hat.height(form, k, hat.ends[k]).w, hat.height(form, k, hat.ends[k + 1]).w, hat.s[k].w,
                                       (hat.ends[k + 1] - hat.ends[k]).w)))
        if not hat.areas[k].finite():
            raise Error("UNURANError: " + f.where + ": the hat has no finite area at " + String(hat.p[k].value()))
    return wanted^


def _touch(mut hat: _Hat, mut f: Density, form: Int, points: List[Real], low: Real, high: Real) raises -> Int:
    """The points that were taken."""
    var kept = List[Real]()
    for k in range(len(points)):  # driver-loop: over the new points
        if points[k].finite() and points[k] >= low and points[k] <= high:
            kept.append(points[k])
    var v = f.values(ASK_PDF, kept)
    var d = f.slopes(kept, low, high)
    var taken = 0
    for k in range(len(kept)):  # driver-loop: over the new points
        if hat.add(form, kept[k], v[k], d[k]):
            taken += 1
    return taken


def hat_table(mut f: Density, center: Real, low: Real, high: Real, form: Int, count: Int, given: List[Real], adapt: Bool,
              ratio: Real) raises -> List[UInt64]:
    """TransformedDensityRejection's table (module note)."""
    var points = given.copy()
    if len(points) == 0:
        var reach = reach_of(f, center, low, high, real(1e-3))
        var wide = (reach.area / reach.height) * real(1.5)
        points.append(reach.center)
        for k in range(count):  # small-loop(the first points): x = c + 1.5 w t / (1 - t^2), t in equal steps of (-1, 1)
            var t = (whole(2 * k + 1) - whole(count)) / whole(count)
            points.append(reach.center + wide * (t / (real(1.0) - t * t)))
    var hat = _Hat()
    _ = _touch(hat, f, form, points, low, high)
    if len(hat.p) == 0:
        raise Error("UNURANError: " + f.where + ": the density is 0 at every construction point: give center, or the points themselves")
    var area = real(0.0)
    var squeezed = real(0.0)
    for round in range(_ROUNDS):  # driver-loop: over the rounds of new points
        var wanted = _measured(hat, f, form, low, high)
        if len(wanted) > 0:
            if _touch(hat, f, form, wanted, low, high) == 0 or round == _ROUNDS - 1 or len(hat.p) > _MOST:
                raise Error("UNURANError: " + f.where + ": no tangent bounds the density toward an end of the domain: give the density's own "
                            + "support as domain")
            continue
        area = real(0.0)
        squeezed = real(0.0)
        var n = len(hat.p)
        for k in range(n):  # driver-loop: over a hat's intervals
            area = area + hat.areas[k]
            squeezed = squeezed + hat.shares[k] * hat.areas[k]
        if not adapt or squeezed >= area * ratio or n >= _MOST or round == _ROUNDS - 1:  # (what is measured last is what is answered)
            break
        var lost = (area - squeezed) / whole(n)
        for k in range(n):  # driver-loop: over a hat's intervals
            if hat.areas[k] * (real(1.0) - hat.shares[k]) >= lost * real(0.99):
                var a = hat.ends[k]
                var b = hat.ends[k + 1]
                if not a.finite():  # twice as far out as the point is from the interval's other end, or from its neighbour
                    wanted.append(hat.p[k] - larger(b - hat.p[k], (real(1.0) / hat.s[k]).size() if form != 0 else (hat.t[k] / hat.s[k]).size()))
                elif not b.finite():
                    wanted.append(hat.p[k] + larger(hat.p[k] - a, (real(1.0) / hat.s[k]).size() if form != 0 else (hat.t[k] / hat.s[k]).size()))
                else:
                    var end = a if (hat.p[k] - a) > (b - hat.p[k]) else b
                    if end.same(low) or end.same(high):  # (the density may be 0 there, where no tangent is: halfway to it)
                        end = hat.p[k] + (end - hat.p[k]) * real(0.5)
                    wanted.append(end)
        if _touch(hat, f, form, wanted, low, high) == 0:
            break
    if not (area > real(0.0)):
        raise Error("UNURANError: " + f.where + ": the hat has no area")
    var n = len(hat.p)
    var t = List[UInt64](length=T_HEAD + 2 * (n + 1) + 5 * n, fill=UInt64(0))
    t[T_MAGIC] = whole(TABLE_MAGIC).w
    t[T_KIND] = whole(TABLE_HAT).w
    t[T_COUNT] = whole(n).w
    t[T_FORM] = whole(form).w
    t[T_LOW] = low.w
    t[T_HIGH] = high.w
    t[T_GUIDE] = whole(n).w
    t[T_A] = area.w
    t[T_B] = squeezed.w
    var below = real(0.0)
    var at = T_HEAD + 2 * (n + 1)
    for k in range(n):  # driver-loop: over a hat's intervals
        t[T_HEAD + k] = (below / area).w
        below = below + hat.areas[k]
        t[T_HEAD + n + 1 + k] = hat.ends[k].w
        t[at + k] = hat.p[k].w
        t[at + n + k] = hat.t[k].w
        t[at + 2 * n + k] = hat.s[k].w
        t[at + 3 * n + k] = hat.shares[k].w
    t[T_HEAD + n] = real(1.0).w
    t[T_HEAD + 2 * n + 1] = high.w
    var piece = 0
    for g in range(n):  # driver-loop: over the guide's entries
        var x = whole(g) / whole(n)
        while piece < n - 1 and Real(t[T_HEAD + piece + 1]) < x:  # (the intervals are walked once for all entries)
            piece += 1
        t[at + 4 * n + g] = whole(piece).w
    return t^


def ratio_table(umax: Real, vmin: Real, vmax: Real, center: Real, low: Real, high: Real) -> List[UInt64]:
    var t = List[UInt64](length=T_HEAD, fill=UInt64(0))
    t[T_MAGIC] = whole(TABLE_MAGIC).w
    t[T_KIND] = whole(TABLE_RATIO).w
    t[T_LOW] = low.w
    t[T_HIGH] = high.w
    t[T_A] = umax.w
    t[T_B] = vmin.w
    t[T_C] = vmax.w
    t[T_D] = center.w
    return t^


def simple_ratio_table(mut f: Density, mode_given: Bool, mode: Real, area: Real, cdf_given: Bool, cdf_at_mode: Real, low: Real,
                       high: Real) raises -> List[UInt64]:
    """SimpleRatioUniforms' table (module note)."""
    var m = mode
    if not mode_given:
        var center = f.middle() if f.is_law() else real(0.0)
        var reach = reach_of(f, center, low, high, real(1e-3))
        m = mode_of(f, reach)
    var at: List[Real] = [m]
    var top = f.values(ASK_PDF, at)[0]
    if not (top > real(0.0) and top.finite()):
        raise Error("UNURANError: " + f.where + ": the density must be positive and finite at the mode, " + String(m.value()))
    var u = top.root()
    var v = area / u
    var below = -v
    var above = v
    if cdf_given:
        below = -(cdf_at_mode * v)
        above = (real(1.0) - cdf_at_mode) * v
    var t = ratio_table(u, below, above, m, low, high)
    t[T_AREA] = area.w
    return t^
