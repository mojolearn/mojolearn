# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DERIVATIVE OF THE GREAT CIRCLE ARC (lane w1097, 2026-12-29; docs/plans/SCIENTIFIC_COMPOSITION.md part (d), T4), written
with autograd/function_rule_kit.mojo; beside spatial's functions since lane w1110b, answered by spatial/rule_rows_spatial.mojo.
G is the gradient of the answer.

spatial.geometric_slerp, y(t) the point of the great circle arc from A to B at the part t of its angle h. A variation of an
arc's ends moves its points as a Jacobi field of the unit sphere: along the arc it is linear in t, across it is the slerp's
own weights. With u the arc's direction at A, u(t) = u cos(t h) - A sin(t h) that at y(t), and G split into a = <G, u(t)> along
the arc and C, what is left of G outside the plane of the arc,
    dA = sum_t (1 - t) a u + sin((1 - t) h) / sin h C,   dB = sum_t t a u(1) + sin(t h) / sin h C,   dt = h a.
Both stand in the tangent planes at A and at B: the ends are points of the sphere, and a step off it has no value (the
function refuses it). No term divides by a power of the angle: at A = B the weights are 1 - t and t, and dt is 0.
THE SINGULAR POINT is an opposite pair, which has no one shortest arc: the guard refuses it, and equal ends that are not on the
sphere, which the function answers without looking. THE NEAR POINTS: where A and B differ by float32's rounding, u is the
direction of that rounding; the two parts' weights are then equal to (h^2), so what u takes from one it gives to the other,
and the sum does not depend on it.

CARE: built once per binding. A backward calls special.elliprc once, for one number (the arc's angle). State: none. Unsafe
memory operations: none."""
from autograd.function_rule_kit import RuleProgram, RuleCall, RuleBuild, rule_mark, RULE_EQ, RULE_GT, RULE_LT

#: the rule's number (lane w919's range 8968 .. 8989)
comptime FN_RULE_ARC = 8968

#: the session's sin and cos (autograd/ops_api.mojo OPS_*; not imported: ops_api imports the rules)
comptime _OP_SIN = 61
comptime _OP_COS = 62


def _inner(mut p: RuleProgram, a: Int, b: Int) raises -> Int:
    """The inner product of the rows of a and b, (rows, 1)."""
    var product = p.mul(a, b)
    return p.sum(product, [1])


def fn_arc_rule(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """spatial.geometric_slerp (module note)."""
    var ia = call.array("start")
    var ib = call.array("end")
    var it = call.array("t")
    if ia < 0 or ib < 0 or it < 0 or call.complex or call.in_shapes[ia].ndim != 1 or call.in_shapes[ib].ndim != 1:
        return False
    var d = call.in_shapes[ia].d[0]
    var m = call.in_shapes[it].count()
    if call.out_shape.count() != m * d:
        return False
    ref q = r.guard
    var ga = q.reshape(q.values(ia, call.in_ids[ia]), [1, d])
    var gb = q.reshape(q.values(ib, call.in_ids[ib]), [1, d])
    # |A + B| under 1e-6, some units of the last place of float32: opposite points
    var both = q.add(ga, gb)
    var apart = _inner(q, both, both)
    var near = q.compare(RULE_LT, apart, q.number(apart, Float32(1e-12)))
    var size = _inner(q, ga, ga)
    var off = q.abs(q.sub(size, q.number(size, Float32(1))))
    var outside = q.compare(RULE_GT, off, q.number(off, Float32(1e-5)))
    r.refuse_if(q.add(near, outside),
                String("start and end are opposite points, which no one shortest arc joins, or equal points off the unit sphere"))
    var a = r.keep_input(ia)
    var b = r.keep_input(ib)
    var t = r.keep_input(it)
    var g = r.gradient()
    ref p = r.backward
    a = p.reshape(p.values(a, call.in_ids[ia]), [1, d])
    b = p.reshape(p.values(b, call.in_ids[ib]), [1, d])
    t = p.reshape(p.values(t, call.in_ids[it]), [m, 1])
    g = p.reshape(g, [m, d])
    # c = cos h, s = sin h, u = (B - A c) / s, 0 where the ends are equal; h = s R_C(c^2, 1) up to a right angle (DLMF
    # 19.2.17), pi less that past it
    var c = _inner(p, a, b)
    var across = p.sub(b, p.mul(a, c))
    var s = p.sqrt(_inner(p, across, across))
    var none = p.number(s, Float32(0))
    var one = p.number(s, Float32(1))
    var still = p.compare(RULE_EQ, s, none)
    var over = p.add(s, still)
    var u = p.div(across, over)
    var carlson = p.call(String("special.elliprc"), [p.mul(c, c), one], rule_mark(String("x"), 0) + ", " + rule_mark(String("y"), 1),
                         [1, 1])
    var sharp = p.mul(s, carlson)
    var blunt = p.sub(p.number(sharp, Float32(3.141592653589793)), sharp)
    var h = p.pick(p.compare(RULE_LT, c, none), blunt, sharp)
    # the weights of the two ends, 1 - t and t where they are equal
    var rest = p.sub(p.number(t, Float32(1)), t)
    var angle = p.mul(t, h)
    var sine = p._unary(_OP_SIN, angle)
    var first = p.pick(still, rest, p.div(p._unary(_OP_SIN, p.mul(rest, h)), over))
    var second = p.pick(still, t, p.div(sine, over))
    var ahead = p.sub(p.mul(p._unary(_OP_COS, angle), u), p.mul(sine, a))
    var along = _inner(p, g, ahead)
    var beside = p.sub(p.sub(g, p.mul(_inner(p, g, a), a)), p.mul(_inner(p, g, u), u))
    if r.wants(ia):
        var part = p.add(p.mul(p.mul(rest, along), u), p.mul(first, beside))
        r.give(ia, p.reshape(p.sum(part, [0]), [d]))
    if r.wants(ib):
        var arrival = p.sub(p.mul(c, u), p.mul(s, a))
        var part = p.add(p.mul(p.mul(t, along), arrival), p.mul(second, beside))
        r.give(ib, p.reshape(p.sum(part, [0]), [d]))
    if r.wants(it):
        var dims = r.forward.shapes[it].dims()
        r.give(it, p.reshape(p.mul(along, h), dims))
    return True
