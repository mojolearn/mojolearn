# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""WHERE A DENSITY HAS ITS MASS, found from a centre by one look at it 2^-60 .. 2^100 away on both sides (161 points a side, asked at
once): the scale at the centre, a first estimate of the area, and how far out what is left of a tail no longer counts. A tail as heavy as
|x|^-(1 + a) holds about |x| f(x) / a beyond x, so |x| f(x) under a share of the area bounds a heavy tail as well as a light one.

Host code of a setup: loops over those points alone. No state."""
from sampling.density import ASK_CDF, ASK_PDF, Density
from sampling.real import Real, larger, real, smaller

comptime LEAST = -60
comptime LOOKS = 161


def ladder() -> List[Real]:
    """2^LEAST, twice it, .."""
    var made = List[Real](capacity=LOOKS)
    var d = real(1.0)
    for _ in range(-LEAST):  # small-loop(the first power)
        d = d * real(0.5)
    for _ in range(LOOKS):  # small-loop(the powers)
        made.append(d)
        d = d + d
    return made^


struct Reach(Movable):
    var center: Real
    var height: Real      # the density at the centre
    var area: Real        # about its integral
    var edges: List[Real]  # rising: a first cut of the mass
    var best: Real        # where the largest value was seen

    def __init__(out self, center: Real):
        self.center = center
        self.height = real(0.0)
        self.area = real(0.0)
        self.edges = List[Real]()
        self.best = center


def _joined(var below: List[Real], center: Real, above: List[Real], extra: List[Real]) -> List[Real]:
    """below (falling), the centre, above (rising) and `extra` between the two ends, as one strictly rising list."""
    var made = List[Real]()
    for k in range(len(below)):  # small-loop(the edges)
        made.append(below[len(below) - 1 - k])
    made.append(center)
    for k in range(len(above)):  # small-loop(the edges)
        made.append(above[k])
    for e in range(len(extra)):  # small-loop(corners and the caller's own points)
        var x = extra[e]
        if not (x > made[0] and x < made[len(made) - 1]):
            continue
        var at = 0
        while made[at] < x:  # small-loop(the edges)
            at += 1
        if x < made[at]:
            made.insert(at, x)
    var strict = List[Real]()
    for k in range(len(made)):  # small-loop(the edges)
        if len(strict) == 0 or strict[len(strict) - 1] < made[k]:
            strict.append(made[k])
    return strict^


def inside(center: Real, low: Real, high: Real) -> Real:
    """A number of the domain: the one given, or the domain's nearest end, moved in."""
    if center > low and center < high:
        return center
    if low.finite() and high.finite():
        return low + (high - low) * real(0.5)
    if low.finite():
        return low + larger(low.size(), real(1.0)) * real(0.5)
    if high.finite():
        return high - larger(high.size(), real(1.0)) * real(0.5)
    return real(0.0)


def reach_of(mut f: Density, given: Real, low: Real, high: Real, share: Real) raises -> Reach:
    """The reach of a density about `given`, each tail cut where less than about `share` of the area is left of it."""
    var steps = ladder()
    var center = inside(given, low, high)
    var made = Reach(center)
    for tried in range(2):  # small-loop(once more from the largest value where the centre has none)
        var points: List[Real] = [center]
        for side in range(2):  # small-loop(below, above)
            for k in range(LOOKS):  # small-loop(the points)
                var x = center - steps[k] if side == 0 else center + steps[k]
                points.append(x if (x > low and x < high) else center)
        var v = f.values(ASK_PDF, points)
        var most = real(0.0)
        for k in range(len(v)):  # small-loop(the points)
            if not (v[k] >= real(0.0)):  # (a NaN too)
                raise Error("UNURANError: " + f.where + ": the density is negative or not a number at " + String(points[k].value()))
            if v[k].finite() and v[k] > most:
                most = v[k]
                made.best = points[k]
        if not (v[0] > real(0.0) and v[0].finite()):
            if tried == 1 or not (most > real(0.0)):
                raise Error("UNURANError: " + f.where + ": the density is 0, or infinite, at the centre " + String(center.value())
                            + " and at every power of two from it: give center, a number where it is large")
            center = made.best
            continue
        if tried == 0 and most > v[0] * real(1024.0):  # (the centre lies far out in a tail: the scale is another there)
            center = made.best
            continue
        made.center = center
        made.height = v[0]
        var sides = List[List[Real]]()
        for side in range(2):  # small-loop(below, above): the areas first
            var own = List[Real]()
            for k in range(LOOKS):  # small-loop(the points)
                var at = 1 + side * LOOKS + k
                own.append(v[at] if (not points[at].same(center) and v[at].finite()) else real(0.0))
            var before = v[0]
            var last = real(0.0)
            for k in range(LOOKS):  # small-loop(the points)
                made.area = made.area + (steps[k] - last) * (before + own[k]) * real(0.5)
                before = own[k]
                last = steps[k]
            sides.append(own^)
        var near = 0  # the first step inside which the density is about the centre's
        while near < LOOKS - 1 and steps[near + 1] * v[0] <= made.area * real(0.0625):  # small-loop(the points)
            near += 1
        var ends = List[List[Real]]()
        for side in range(2):  # small-loop(below, above)
            var last = LOOKS - 1
            while last >= 0 and steps[last] * sides[side][last] <= made.area * share:  # small-loop(the points)
                last -= 1
            var end = low if side == 0 else high
            if last == LOOKS - 1:
                raise Error("UNURANError: " + f.where + ": the density's tail " + ("below" if side == 0 else "above")
                            + " does not fall: its integral has no end, or its support is not given (domain)")
            var edges = List[Real]()
            for k in range(min(near, last + 1), last + 2):  # small-loop(the points up to the first past the last that counts)
                var x = center - steps[k] if side == 0 else center + steps[k]
                if not (x > low and x < high):
                    break
                edges.append(x)
            if end.finite():
                var reached = center - steps[last + 1] if side == 0 else center + steps[last + 1]
                if (reached <= low) if side == 0 else (reached >= high):
                    edges.append(end)
            ends.append(edges^)
        made.edges = _joined(ends[0].copy(), center, ends[1], f.corners())
        return made^
    return made^


def reach_of_cdf(mut f: Density, given: Real, low: Real, high: Real, share: Real, extra: List[Real], bottom: Real, held: Real) raises -> List[Real]:
    """The first cut from a distribution function alone: out to where less than `share` of the domain's own probability, `held` from
    `bottom` on, is left on either side."""
    var steps = ladder()
    var center = inside(given, low, high)
    for tried in range(2):  # small-loop(once more from the number nearest the median)
        var points: List[Real] = [center]
        for side in range(2):  # small-loop(below, above)
            for k in range(LOOKS):  # small-loop(the points)
                var x = center - steps[k] if side == 0 else center + steps[k]
                points.append(smaller(larger(x, low), high))
        var v = f.values(ASK_CDF, points)
        var nearest = 0
        for k in range(len(v)):  # small-loop(the points)
            if not (v[k] >= real(0.0) and v[k] <= real(1.0)):
                raise Error("UNURANError: " + f.where + ": cdf is not a probability at " + String(points[k].value()))
            v[k] = (v[k] - bottom) / held
        for k in range(len(v)):  # small-loop(the points)
            if points[k].finite() and (v[k] - real(0.5)).size() < (v[nearest] - real(0.5)).size():
                nearest = k
        if tried == 0 and (v[0] - real(0.5)).size() > real(0.4375) and nearest != 0:
            center = points[nearest]
            continue
        var near = 0
        while near < LOOKS - 1 and v[1 + LOOKS + near + 1] - v[1 + near + 1] <= real(0.0625):  # small-loop(the points)
            near += 1
        var ends = List[List[Real]]()
        for side in range(2):  # small-loop(below, above)
            var edges = List[Real]()
            var ended = False
            for k in range(near, LOOKS):  # small-loop(the points)
                var x = points[1 + side * LOOKS + k]
                edges.append(x)
                var left = v[1 + k] if side == 0 else real(1.0) - v[1 + LOOKS + k]
                if left <= share or x.same(low if side == 0 else high):
                    ended = True
                    break
            if not ended:
                raise Error("UNURANError: " + f.where + ": cdf does not come near " + ("0" if side == 0 else "1")
                            + ": it is no distribution function on this domain")
            ends.append(edges^)
        var turns = f.corners()
        turns.extend(extra.copy())
        return _joined(ends[0].copy(), center, ends[1], turns)
    return List[Real]()


def mode_of(mut f: Density, reach: Reach) raises -> Real:
    """The place of the largest value, for a density that rises to it and falls from it: sixteen parts of the bracket about the largest
    value seen, 40 times."""
    var low = reach.edges[0]
    var high = reach.edges[len(reach.edges) - 1]
    var steps = ladder()
    for k in range(LOOKS):  # small-loop(the points looked at): the bracket
        for side in range(2):  # small-loop(below, above)
            var x = reach.center - steps[k] if side == 0 else reach.center + steps[k]
            low = x if (x < reach.best and x > low) else low
            high = x if (x > reach.best and x < high) else high
    if reach.center < reach.best and reach.center > low:
        low = reach.center
    if reach.center > reach.best and reach.center < high:
        high = reach.center
    var best = reach.best
    for _ in range(40):  # small-loop(the rounds)
        var points: List[Real] = [best]
        var width = (high - low) * real(0.0625)
        for k in range(17):  # small-loop(the parts)
            points.append(low + width * real(Float64(k)))
        var v = f.values(ASK_PDF, points)
        var at = 0
        for k in range(1, 18):  # small-loop(the parts)
            if v[k] > v[at] and v[k].finite():
                at = k
        var center = points[at]
        if not (width > real(0.0)):
            break
        best = center
        low = larger(low, center - width)
        high = smaller(high, center + width)
    return best
