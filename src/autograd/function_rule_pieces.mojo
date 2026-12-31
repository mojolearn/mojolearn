# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A MAP MADE OF LINE PIECES BETWEEN KNOTS (lane w1268), one body for the statements of the fitted maps that are one: an isotonic fit
(x_linear/rules_isotonic.mojo) and a feature's quantiles, there and back (x_prep/rules_quantiles.mojo).

With knots a_0 <= a_1 <= ... and heights h_0, h_1, ... the value at z in [a_i, a_(i+1)) is h_i + (z - a_i) (h_(i+1) - h_i) / (a_(i+1) - a_i),
before the first knot h_0 and from the last one on its own. It moves with z, the knots and the heights. WHERE z IS A KNOT the value has a
derivative in z, and in that knot, only where the two pieces beside it have one slope: refused in words elsewhere, when either is wanted.

CARE: once per node, output and set of shapes; the largest array has an element a line, a point and a knot, which the caller bounds.
State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RULE_GE, RULE_GT
from autograd.function_rule_state import RuleStatement


def line_pieces(mut s: RuleStatement, knots: Int, heights: Int, at: Int, kinks: Bool) raises -> Int:
    """(lines, n): the map of `knots` and `heights` (lines, m), each line ascending in its knots, at `at` (lines, n). `kinks`: a gradient
    is wanted in `at` or in the knots."""
    var lines = s.p.dim(at, 0)
    var n = s.p.dim(at, 1)
    var m = s.p.dim(knots, 1)
    if m == 1:
        return s.p.add(heights, s.p.full([lines, n], Float32(0)))
    var points = s.p.reshape(s.hold(at), [lines, n, 1])
    var marks = s.p.reshape(s.hold(knots), [lines, 1, m])
    # how many knots are not above the point: the piece is the one that begins at the last of them
    var count = s.hold(s.p.reshape(s.p.sum(s.p.compare(RULE_GE, points, marks), [2]), [lines, n]))
    var place = _piece(s, count, m)
    var next = s.p.add(place, s.p.number(place, Float32(1)))
    var names: List[String] = [String("c"), String("m"), String("x"), String("a"), String("b"), String("u"), String("v")]
    var made = s.formula(String("where(lt(c,1),u,where(ge(c,m),v,u+(x-a)*(v-u)/where(gt(b,a),b-a,1)))"), names,
                         [count, s.constant(Float64(m)), at, s.picked(knots, place), s.picked(knots, next), s.picked(heights, place),
                          s.picked(heights, next)])
    if kinks and s.side == 1:  # (the guard's program alone reads it)
        var before = s.hold(s.p.reshape(s.p.sum(s.p.compare(RULE_GT, points, marks), [2]), [lines, n]))
        var last = s.constant(Float64(m - 1))
        var left = s.picked(heights, s.hold(s.formula(String("where(gt(c,k),k,c)"), [String("c"), String("k")], [before, last])))
        var right = s.picked(heights, s.hold(s.formula(String("where(lt(c,1),0,c-1)"), [String("c")], [count])))
        var beside: List[String] = [String("c"), String("d"), String("p"), String("q"), String("u"), String("v")]
        var broken = s.formula(
            String("gt(d,c)*gt(gt(abs(p-q),0.0001*(abs(p)+abs(q)))+gt(abs(u-v),0.00001*(abs(u)+abs(v))),0)"), beside,
            [before, count, _slope(s, knots, heights, before, m), _slope(s, knots, heights, count, m), left, right])
        s.refuse(broken, String("a point lies on a knot, where the line pieces on its two sides have different slopes"))
    return made


def _piece(mut s: RuleStatement, count: Int, m: Int) raises -> Int:
    """The number of the piece that `count` knots begin at or before, 0 to m - 2."""
    return s.hold(s.formula(String("where(lt(c,1),0,where(gt(c,k),k-1,c-1))"), [String("c"), String("k")], [count, s.constant(Float64(m - 1))]))


def _slope(mut s: RuleStatement, knots: Int, heights: Int, count: Int, m: Int) raises -> Int:
    """The slope of the piece after `count` knots, 0 outside them."""
    var place = _piece(s, count, m)
    var next = s.p.add(place, s.p.number(place, Float32(1)))
    var names: List[String] = [String("c"), String("k"), String("a"), String("b"), String("u"), String("v")]
    return s.formula(String("where(lt(c,1),0,where(gt(c,k),0,(v-u)/where(gt(b,a),b-a,1)))"), names,
                     [count, s.constant(Float64(m - 1)), s.picked(knots, place), s.picked(knots, next), s.picked(heights, place),
                      s.picked(heights, next)])
