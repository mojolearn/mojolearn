# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ROTATIONS AND RIGID TRANSFORMS (lane w1106, 2026-12-29; docs/plans/SCIENTIFIC_COMPOSITION.md part (d) T4): the functions of
spatial.transform as their own formulas (autograd/function_rule_state.mojo), a quaternion being (x, y, z, w) = (v, w).

  product                     (w1 v2 + w2 v1 + v1 x v2, w1 w2 - v1 v2);  inverse (-v, w);  the matrix of a quaternion, its squares
  from a rotation vector r    v = r sin(a/2) / a, w = cos(a/2), a = |r|: even functions of a, by their series in a^2 below 0.01
  to a rotation vector        v 2 atan(|v| / w) N / |v|, N = |q|, of the one of q and -q with w not below 0; by its series near
                              no turn, and atan by the library's 2F1
  power                       the rotation vector n times over
  a matrix' quaternion        a rotation M moves by the angular velocity o, the vector of the antisymmetric part of dM M':
                              dq = (w o + o x v, -o v) / 2. A matrix off the rotations by more than 1e-3 is refused: the function
                              takes the nearest rotation there, another map
  Euler and Davenport angles  the half sum and the half difference of two of them are angles of the plane, atan2(b, a) and
                              atan2(d, c), d atan2(y, x) = (x dy - y dx) / (x^2 + y^2); the middle one 2 atan2(sqrt(c^2 + d^2),
                              sqrt(a^2 + b^2)). At gimbal lock both denominators vanish: refused
  mean, align_vectors         q is the eigenvector of the greatest eigenvalue l of a symmetric K (4, 4): dq = (l I - K)^+ dK q;
                              the distance left in align_vectors has the derivative at a fixed q (q is where it is least)
  slerp                       from the rotation before t by a power of the turn to the next
  rigid transforms            (R, t; 0, 1): products of blocks; exponential coordinates (r, u): R of r, t = (I + k1 S + k2 S S) u,
                              S the cross product with r; dual quaternions (q, t q / 2)

  rotation_spline             the rates r at the inner times solve F(r) = 0, the continuity of the angular acceleration, linear in r but
                              for the part quadratic in it: r less F's change over dF/dr (lane w1248). The coefficients are formulas of
                              r, the times and the turns between neighbours
  rotation_spline_evaluate    the cubic of its piece, then the rotation, the rate or the acceleration of its rotation vector

REFUSED in words: rotation_reduce (a search over a group), align_vectors of one pair or with infinite weights, a mean over some of
several axes.

WHERE IT LIVES (lane w1110, 2026-12-30; AGENTS.md "Where a body lives"). This module was
autograd/function_rules_rotations.mojo (`git mv`): it lives with the functions it differentiates (astro/rotation_*.mojo)
and is answered by their rows, astro/rule_rows_rotations.mojo, in the unit that holds them (rotations). It imports the rule
kit alone: the two steps it read from the maps' module are autograd/function_rule_steps.mojo's.

CARE: once per node, output and set of shapes; the loops are over axes of a sequence. State: none."""
from autograd.function_rule_kit import RuleCall, RULE_EQ, RULE_GE, RULE_GT, RULE_LT
from autograd.function_rule_state import RuleStatement
from autograd.rule_text import rule_row
from autograd.function_rule_steps import _add_at, _counting, _index, _spread

comptime ROTATIONS_FIRST = 20500

comptime ROTATION_NAMES: StaticString = """
rotation_from_quat,rotation_from_matrix,rotation_from_rotvec,rotation_from_mrp,rotation_from_euler,rotation_from_davenport
rotation_as_quat,rotation_as_matrix,rotation_as_rotvec,rotation_as_mrp,rotation_as_euler,rotation_as_davenport
rotation_multiply,rotation_inv,rotation_power,rotation_magnitude,rotation_apply,rotation_mean,rotation_concatenate
rotation_align_vectors,slerp,rotation_spline,rotation_spline_evaluate
rigid_transform_from_matrix,rigid_transform_from_rotation,rigid_transform_from_translation,rigid_transform_from_components
rigid_transform_from_exp_coords,rigid_transform_from_dual_quat,rigid_transform_as_exp_coords,rigid_transform_as_dual_quat
rigid_transform_as_components,rigid_transform_multiply,rigid_transform_inv,rigid_transform_power,rigid_transform_apply
rigid_transform_mean,rigid_transform_concatenate
"""

comptime _DEGREE = Float32(0.017453292519943295)
comptime _RADIAN = Float32(57.29577951308232)


def fn_rotations_find(name: String) raises -> Int:
    """The rule of the function 'spatial.transform.<name>', -1 for a function without one here."""
    if not name.startswith("spatial.transform."):
        return -1
    var row = String("")
    return ROTATIONS_FIRST if rule_row(ROTATION_NAMES, String(name[byte=18:]), row) >= 0 else -1


def fn_rotations_words(name: String) raises -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if fn_rotations_find(name) < 0:
        return String("")
    if name.endswith(".rotation_spline"):
        return String(". Its rule serves times and rotations")
    if name.endswith(".rotation_spline_evaluate"):
        return String(". Its rule serves times, rotations, coeff and t")
    return String(". Its rule serves the rotations, vectors, angles and times (a mean: over all of them)")


# ================================================================================================ steps
def _part(mut s: RuleStatement, v: Int, k: Int) raises -> Int:
    """Number k of the last axis, (.., 1)."""
    return s.p.narrow(v, -1, k, 1)


def _dot(mut s: RuleStatement, a: Int, b: Int) raises -> Int:
    var each = s.p.mul(a, b)
    var last: List[Int] = [s.p.rank(each) - 1]
    return s.p.sum(each, last)


def _cross(mut s: RuleStatement, a: Int, b: Int) raises -> Int:
    var parts = List[Int]()
    for k in range(3):  # small-loop(the three components)
        var i = (k + 1) % 3
        var j = (k + 2) % 3
        var first = s.p.mul(_part(s, a, i), _part(s, b, j))
        var second = s.p.mul(_part(s, a, j), _part(s, b, i))
        parts.append(s.p.sub(first, second))
    return s.p.join(parts, -1)


def _vector(mut s: RuleStatement, q: Int) raises -> Int:
    return s.p.narrow(q, -1, 0, 3)


def _made_of(mut s: RuleStatement, v: Int, w: Int) raises -> Int:
    return s.p.join([v, w], -1)


def _product(mut s: RuleStatement, p: Int, q: Int) raises -> Int:
    var pv = _vector(s, p)
    var qv = _vector(s, q)
    var pw = _part(s, p, 3)
    var qw = _part(s, q, 3)
    var mixed = s.p.add(s.p.mul(pw, qv), s.p.mul(qw, pv))
    var v = s.p.add(mixed, _cross(s, pv, qv))
    var w = s.p.sub(s.p.mul(pw, qw), _dot(s, pv, qv))
    return _made_of(s, v, w)


def _inverse(mut s: RuleStatement, q: Int) raises -> Int:
    var v = s.p.scale(_vector(s, q), Float32(-1))
    return _made_of(s, v, _part(s, q, 3))


def _upright(mut s: RuleStatement, q: Int) raises -> Int:
    """Of q and -q the one whose w is not below 0."""
    var w = _part(s, q, 3)
    var side = s.formula(String("where(lt(w,0),-1,1)"), [String("w")], [w])
    return s.p.mul(q, s.hold(side))


def _of_rotvec(mut s: RuleStatement, r: Int) raises -> Int:
    var a2 = _dot(s, r, r)
    var share = s.formula(
        String("where(lt(a,0.01),0.5-a*(0.020833333333333332-a*(0.00026041666666666666-a*0.0000015500992063492063)),")
        + "sin(0.5*sqrt(where(lt(a,0.01),1,a)))/sqrt(where(lt(a,0.01),1,a)))", [String("a")], [a2])
    var w = s.formula(
        String("where(lt(a,0.01),1-a*(0.125-a*(0.0026041666666666665-a*0.000021701388888888888)),")
        + "cos(0.5*sqrt(where(lt(a,0.01),1,a))))", [String("a")], [a2])
    var v = s.p.mul(r, share)
    return _made_of(s, v, w)


def _to_rotvec(mut s: RuleStatement, given: Int) raises -> Int:
    var q = _upright(s, given)
    var v = _vector(s, q)
    var w = _part(s, q, 3)
    var n2 = _dot(s, v, v)
    # 2 atan(r / w) N / r, r = |v|: near no turn 2 (1 - t / 3 + t^2 / 5 - ..) N / w with t = r^2 / w^2
    var share = s.formula(
        String("N=sqrt(n+w*w);F=lt(n,0.01*w*w);T=where(F,n/(w*w),0);R=sqrt(where(F,1,n));")
        + "Y=where(F,0,where(gt(R,w),w/R,R/w));A=Y*hyp2f1(0.5,1,1.5,-Y*Y);"
        + "where(F,2*N/w*(1-T*(0.3333333333333333-T*(0.2-T*(0.14285714285714285-T*0.1111111111111111)))),"
        + "2*N/R*where(gt(R,w),1.5707963267948966-A,A))", [String("n"), String("w")], [n2, w])
    return s.p.mul(v, share)


def _matrix_of(mut s: RuleStatement, q: Int) raises -> Int:
    """(.., 3, 3): the matrix of a quaternion, the function's own squares."""
    var x = _part(s, q, 0)
    var y = _part(s, q, 1)
    var z = _part(s, q, 2)
    var w = _part(s, q, 3)
    var names: List[String] = [String("x"), String("y"), String("z"), String("w")]
    var values: List[Int] = [x, y, z, w]
    var texts: List[String] = [
        String("x*x-y*y-z*z+w*w"), String("2*(x*y-z*w)"), String("2*(x*z+y*w)"),
        String("2*(x*y+z*w)"), String("y*y-x*x-z*z+w*w"), String("2*(y*z-x*w)"),
        String("2*(x*z-y*w)"), String("2*(y*z+x*w)"), String("z*z-x*x-y*y+w*w"),
    ]
    var parts = List[Int]()
    for k in range(9):  # small-loop(the matrix' numbers)
        parts.append(s.formula(texts[k], names, values))
    var dims = s.p.lead(q, 1)
    dims.append(3)
    dims.append(3)
    var flat = s.p.join(parts, -1)
    return s.p.reshape(flat, dims)


def _apply(mut s: RuleStatement, m: Int, v: Int, turned: Bool) raises -> Int:
    """m v, or m' v, of vectors in the last axis."""
    var tall = s.p.dims(v)
    tall.append(1)
    var column = s.p.reshape(v, tall)
    var by = s.p.transpose(m) if turned else m
    var made = s.p.matmul(by, column)
    return s.p.reshape(made, _shorter(s.p.dims(made)))


def _shorter(dims: List[Int]) -> List[Int]:
    var made = dims.copy()
    _ = made.pop()
    return made^


def _angle(mut s: RuleStatement, y: Int, x: Int) raises -> Int:
    """What moves as atan2(y, x) does, from 0: (x dy - y dx) / (x^2 + y^2)."""
    var size = s.p.add(s.p.mul(x, x), s.p.mul(y, y))
    var made = s.along(s.p.scale(size, Float32(0)), y, s.p.div(x, size))
    return s.along(made, x, s.p.scale(s.p.div(y, size), Float32(-1)))


def _of_matrix(mut s: RuleStatement, m: Int, q: Int) raises -> Int:
    """The quaternion q (a number) as it moves with the rotation matrix m (.., 3, 3) it is of."""
    var still = _matrix_of(s, q)
    if s.side == 1:
        var off = s.p.abs(s.p.sub(m, still))
        var far = s.p.compare(RULE_GT, off, s.p.number(off, Float32(0.001)))
        s.refuse(far, String("a matrix is no rotation, so the function answers the nearest one"))
    var turn = s.p.matmul(s.p.sub(m, s.hold(m)), s.p.transpose(s.hold(still)))
    var rows = s.p.lead(turn, 2)
    rows.append(9)
    var flat = s.p.reshape(turn, rows)
    # (the vector of the antisymmetric part: (T_21 - T_12, T_02 - T_20, T_10 - T_01) / 2)
    var o = s.p.join([s.p.sub(_part(s, flat, 7), _part(s, flat, 5)), s.p.sub(_part(s, flat, 2), _part(s, flat, 6)),
                      s.p.sub(_part(s, flat, 3), _part(s, flat, 1))], -1)
    o = s.p.scale(o, Float32(0.25))  # (half the vector, and half of it a quaternion's rate)
    var none = s.p.scale(_part(s, o, 0), Float32(0))
    var rate = _made_of(s, o, none)
    var held = s.hold(q)
    return s.p.add(held, _product(s, rate, held))


def _greatest(mut s: RuleStatement, k: Int, q: Int) raises -> Int:
    """The unit eigenvector q (4, a number) of the greatest eigenvalue of the symmetric k (4, 4), as it moves with k."""
    var column = s.hold(s.p.reshape(q, [4, 1]))
    var still = s.hold(k)
    var by = s.p.matmul(still, column)
    var most = s.p.matmul(s.p.transpose(column), by)
    var unit = s.p.pattern(4, RULE_EQ)
    var apart = s.p.sub(s.p.mul(unit, most), still)
    var inverse = s.p.call(String("linalg.pinv"), [apart], String("\"a\": {\"@input\": 0}"), [4, 4])
    if s.side == 1:
        # three directions beside q: the pseudo-inverse times the matrix has the trace 3
        var seen = s.total(s.p.mul(s.p.matmul(inverse, apart), unit))
        var few = s.p.compare(RULE_LT, seen, s.constant(2.5))
        s.refuse(few, String("the greatest eigenvalue is not alone, so no one rotation is the best"))
    var moved = s.p.matmul(s.p.sub(k, still), column)
    var step = s.p.matmul(s.hold(inverse), moved)
    return s.p.line(s.p.add(column, step))


def _rigid(mut s: RuleStatement, r: Int, t: Int) raises -> Int:
    """(.., 4, 4) of a rotation matrix (.., 3, 3) and a translation (.., 3), whose leading axes broadcast."""
    var tall = s.p.dims(t)
    tall.append(1)
    var column = s.p.reshape(t, tall)
    var first = s.p.sum(s.p.scale(column, Float32(0)), [s.p.rank(column) - 2])
    var both = s.p.add(r, first)  # (r at every translation)
    var second = s.p.sum(s.p.scale(r, Float32(0)), [s.p.rank(r) - 2, s.p.rank(r) - 1])
    var moved = s.p.add(column, second)  # (the translation at every r)
    var above = s.p.join([both, moved], -1)
    var made = s.p.pad(above, s.p.rank(above) - 2, 0, 1)
    var corner = s.p.pad(s.p.pad(s.p.full([1, 1], Float32(1)), 0, 3, 0), 1, 3, 0)
    return s.p.add(made, corner)


def _turn_of(mut s: RuleStatement, m: Int) raises -> Int:
    """The rotation (.., 3, 3) of a transform (.., 4, 4)."""
    return s.p.narrow(s.p.narrow(m, -2, 0, 3), -1, 0, 3)


def _move_of(mut s: RuleStatement, m: Int) raises -> Int:
    """The translation (.., 3) of a transform (.., 4, 4)."""
    var column = s.p.narrow(s.p.narrow(m, -2, 0, 3), -1, 3, 1)
    return s.p.reshape(column, _shorter(s.p.dims(column)))


def _quat_of(mut s: RuleStatement, r: Int) raises -> Int:
    """The quaternion of a rotation matrix (.., 3, 3): the function's own value, and how it moves."""
    var dims = s.p.lead(r, 2)
    dims.append(4)
    var q = s.p.call(String("spatial.transform.rotation_from_matrix"), [r], String("\"matrix\": {\"@input\": 0}"), dims)
    return _of_matrix(s, r, s.hold(q))


def _screwed(mut s: RuleStatement, r: Int, u: Int, back: Bool) raises -> Int:
    """(I + k1 S + k2 S S) u, S u = r x u: the translation of exponential coordinates, or (`back`) the inverse, I - S / 2 + k S S."""
    var a2 = _dot(s, r, r)
    var once = _cross(s, r, u)
    var twice = _cross(s, r, once)
    var names: List[String] = [String("a")]
    if back:
        # (1 - (n / 2) cot(n / 2)) / n^2
        var k = s.formula(
            String("N=sqrt(where(lt(a,0.25),1,a));where(lt(a,0.25),0.08333333333333333+a*(0.001388888888888889+a*0.00003306878306878307),")
            + "(1-0.5*N*cos(0.5*N)/sin(0.5*N))/where(lt(a,0.25),1,a))", names, [a2])
        return s.p.add(s.p.sub(u, s.p.scale(once, Float32(0.5))), s.p.mul(twice, k))
    var k1 = s.formula(
        String("N=sqrt(where(lt(a,0.25),1,a));where(lt(a,0.25),0.5-a*(0.041666666666666664-a*(0.001388888888888889-")
        + "a*0.0000248015873015873)),(1-cos(N))/where(lt(a,0.25),1,a))", names, [a2])
    var k2 = s.formula(
        String("N=sqrt(where(lt(a,0.25),1,a));where(lt(a,0.25),0.16666666666666666-a*(0.008333333333333333-")
        + "a*(0.0001984126984126984-a*0.0000027557319223985893)),(N-sin(N))/(N*where(lt(a,0.25),1,a)))", names, [a2])
    return s.p.add(u, s.p.add(s.p.mul(once, k1), s.p.mul(twice, k2)))


def _reordered(mut s: RuleStatement, q: Int, first: Bool) raises -> Int:
    """(w, x, y, z) as (x, y, z, w) (`first`), or the other way round."""
    if first:
        return s.p.join([s.p.narrow(q, -1, 1, 3), _part(s, q, 0)], -1)
    return s.p.join([_part(s, q, 3), _vector(s, q)], -1)


# ================================================================================================ the statements
def fn_rotations_state(rule: Int, call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The function's formula (module note); -1: no rule for these arguments."""
    var name = String(call.name[byte=18:])
    if name.startswith("rigid_transform_"):
        return _transforms(call, s, String(name[byte=16:]))
    if name == "slerp":
        return _slerp(s)
    if name == "rotation_spline":
        return _spline(s) if call.output == 0 else -1
    if name == "rotation_spline_evaluate":
        return _spline_at(call, s) if call.output == 0 else -1
    var short = String(name[byte=9:])
    name = short^
    if call.output != 0 and name != "align_vectors":
        return -1
    var degrees = call.truth("degrees", False)
    if name == "from_quat":
        var q = s.arg(String("quat"))
        if q < 0:
            return -1
        if call.truth("scalar_first", False):
            q = _reordered(s, q, True)
        return s.p.div(q, s.p.sqrt(_dot(s, q, q))) if call.truth("normalize", True) else s.p.add(q, s.p.number(q, Float32(0)))
    if name == "from_matrix":
        var m = s.arg(String("matrix"))
        return -1 if m < 0 else _of_matrix(s, m, s.answer)
    if name == "from_rotvec":
        var r = s.arg(String("rotvec"))
        return -1 if r < 0 else _of_rotvec(s, s.p.scale(r, _DEGREE if degrees else Float32(1)))
    if name == "from_mrp":
        var r = s.arg(String("mrp"))
        if r < 0:
            return -1
        var n2 = _dot(s, r, r)
        var share = s.formula(String("2/(1+n)"), [String("n")], [n2])
        return _made_of(s, s.p.mul(r, share), s.formula(String("(1-n)/(1+n)"), [String("n")], [n2]))
    if name == "from_euler" or name == "from_davenport":
        return _from_angles(call, s, name == "from_davenport", degrees)
    if name == "concatenate":
        var parts = s.items(String("rotations"))
        return _together(s, parts, 1)
    if name == "align_vectors":
        return _aligned(call, s)
    var q = s.arg(String("quat"))
    if q < 0:
        return -1
    if name == "as_quat":
        var made = q
        if call.truth("canonical", False):
            var dims = s.p.dims(q)
            var known = s.p.reshape(s.answer, dims)
            if call.truth("scalar_first_answer", False):
                known = _reordered(s, known, True)
            made = s.p.mul(q, s.hold(s.p.sign(_dot(s, q, known))))
        if call.truth("scalar_first_answer", False):
            return _reordered(s, made, False)
        return s.p.add(made, s.p.number(made, Float32(0)))
    if name == "as_matrix":
        return _matrix_of(s, q)
    if name == "as_rotvec":
        return s.p.scale(_to_rotvec(s, q), _RADIAN if degrees else Float32(1))
    if name == "as_mrp":
        var up = _upright(s, q)
        var under = s.formula(String("1+w"), [String("w")], [_part(s, up, 3)])
        return s.p.div(_vector(s, up), under)
    if name == "as_euler" or name == "as_davenport":
        return _to_angles(call, s, q, name == "as_davenport", degrees)
    if name == "multiply":
        var other = s.arg(String("other"))
        if other < 0:
            return -1
        var dims = call.out_shape.dims()
        return _product(s, _spread(s.p, q, dims), _spread(s.p, other, dims))
    if name == "inv":
        return _inverse(s, q)
    if name == "power":
        return _powered(s, q, call.real("n", 1.0))
    if name == "magnitude":
        var up = _upright(s, q)
        var v = _vector(s, up)
        var size = s.p.sqrt(_dot(s, v, v))
        return s.p.scale(_angle(s, size, _part(s, up, 3)), Float32(2))
    if name == "apply":
        var v = s.arg(String("vectors"))
        return -1 if v < 0 else _apply(s, _matrix_of(s, q), v, call.truth("inverse", False))
    if name == "mean" and s.arg(String("axis")) < 0 and call.at("axis") < 0:
        return _mean_of(s, s.p.reshape(q, [s.p.shapes[q].count() // 4, 4]), s.answer)
    return -1


def _powered(mut s: RuleStatement, q: Int, n: Float64) raises -> Int:
    if n == 0.0:
        return s.p.add(s.p.scale(q, Float32(0)), s.hold(s.p.reshape(s.answer, s.p.dims(q))))
    if n == 1.0:
        return s.p.add(q, s.p.number(q, Float32(0)))
    if n == -1.0:
        return _inverse(s, q)
    return _of_rotvec(s, s.p.scale(_to_rotvec(s, q), Float32(n)))


def _together(mut s: RuleStatement, parts: List[Int], tail: Int) raises -> Int:
    """The items one behind another along a leading axis, a single one (`tail` axes) as one place of it."""
    if len(parts) == 0:
        return -1
    var made = List[Int]()
    for k in range(len(parts)):  # small-loop(the items)
        var dims = s.p.dims(parts[k])
        if len(dims) == tail:
            dims.insert(0, 1)
        made.append(s.p.reshape(parts[k], dims))
    var y = s.p.join(made, 0)
    return s.p.add(y, s.p.number(y, Float32(0)))


def _axis_number(letter: UInt8) -> Int:
    var c = Int(letter)
    if c == ord("x") or c == ord("X"):
        return 0
    return 1 if c == ord("y") or c == ord("Y") else 2


def _from_angles(call: RuleCall, mut s: RuleStatement, given_axes: Bool, degrees: Bool) raises -> Int:
    var angles = s.arg(String("angles"))
    var axes = s.arg(String("axes"))
    if angles < 0 or (given_axes and axes < 0):
        return -1
    var word = call.text("order" if given_axes else "seq", String(""))
    var count = word.byte_length()
    if given_axes:
        if s.p.rank(axes) == 1:
            axes = s.p.reshape(axes, [1, 3])
        count = s.p.dim(axes, -2)
    if count < 1:
        return -1
    if s.p.rank(angles) == 0:
        angles = s.p.reshape(angles, [1])
    if s.p.dim(angles, -1) != count:
        return -1
    var letters = word.as_bytes()
    var extrinsic = (word == "e" or word == "extrinsic") if given_axes else Int(letters[0]) >= ord("a")
    if degrees:
        angles = s.p.scale(angles, _DEGREE)
    var q = -1
    for k in range(count):  # small-loop(the sequence's axes: at most three)
        var half = s.p.scale(_part(s, angles, k), Float32(0.5))
        var sine = s.sin(half)
        var cosine = s.cos(half)
        var turn: Int
        if given_axes:
            var row = s.p.narrow(axes, -2, k, 1)
            var axis = s.p.reshape(row, _without_last_but_one(s.p.dims(row)))
            axis = s.p.div(axis, s.p.sqrt(_dot(s, axis, axis)))
            var v = s.p.mul(axis, sine)
            cosine = s.p.add(cosine, s.p.scale(_part(s, v, 0), Float32(0)))  # (at every one of the axes' sets)
            turn = _made_of(s, v, cosine)
        else:
            var none = s.p.scale(sine, Float32(0))
            var parts: List[Int] = [none, none, none, cosine]
            parts[_axis_number(letters[k])] = sine
            turn = s.p.join(parts, -1)
        if q < 0:
            q = turn
        else:
            q = _product(s, turn, q) if extrinsic else _product(s, q, turn)
    return q


def _without_last_but_one(dims: List[Int]) -> List[Int]:
    var made = List[Int]()
    for k in range(len(dims)):  # small-loop(the axes)
        if k != len(dims) - 2:
            made.append(dims[k])
    return made^


def _to_angles(call: RuleCall, mut s: RuleStatement, q: Int, given_axes: Bool, degrees: Bool) raises -> Int:
    """The three angles as they move with q: the reference's a, b, c, d of the sequence (astro/rotation_math.mojo `angles_of`)."""
    var a: Int
    var b: Int
    var c: Int
    var d: Int
    var extrinsic: Bool
    var tail_sign = Float32(1)
    var middle_sign = 1
    if given_axes:
        var axes = s.arg(String("axes"))
        if axes < 0 or s.wants(String("axes")):
            return -1
        if s.p.rank(axes) != 2:
            return -1
        var word = call.text("order", String(""))
        extrinsic = word == "e" or word == "extrinsic"
        var n = List[Int]()
        for k in range(3):  # small-loop(the three axes)
            var row = s.p.reshape(s.p.narrow(axes, 0, k, 1), [3])
            n.append(s.p.div(row, s.p.sqrt(_dot(s, row, row))))
        var n1 = n[0] if extrinsic else n[2]
        var n3 = n[2] if extrinsic else n[0]
        var across = _cross(s, n1, n[1])
        # the angle between the outer axes, its sign taken by the middle axis: its half's sine and cosine from its cosine
        var y = _dot(s, n3, across)
        var x = _dot(s, n3, n1)
        var side = s.formula(String("where(lt(y,0),-1,1)"), [String("y")], [y])
        var n2 = s.p.mul(n[1], side)
        across = s.p.mul(across, side)
        var sine = s.formula(String("sqrt(0.5*abs(1-x))"), [String("x")], [x])
        var cosine = s.formula(String("sqrt(0.5*abs(1+x))"), [String("x")], [x])
        var turn = s.hold(_made_of(s, s.p.mul(n2, sine), cosine))
        var moved = _product(s, _spread(s.p, turn, s.p.dims(q)), q)
        var v = _vector(s, moved)
        a = _part(s, moved, 3)
        b = _dot(s, v, n1)
        c = _dot(s, v, n2)
        d = _dot(s, v, across)
        # (the middle angle is turned back with its axis)
        var second = s.p.mul(_middle(s, a, b, c, d), side)
        return _three(s, a, b, c, d, extrinsic, tail_sign, second, degrees)
    var word = call.text("seq", String(""))
    if word.byte_length() != 3:
        return -1
    var letters = word.as_bytes()
    extrinsic = Int(letters[0]) >= ord("a")
    var i = _axis_number(letters[0] if extrinsic else letters[2])
    var j = _axis_number(letters[1])
    var k = _axis_number(letters[2] if extrinsic else letters[0])
    var symmetric = i == k
    if symmetric:
        k = 3 - i - j
    if (i - j) * (j - k) * (k - i) != 2:
        middle_sign = -1
    var qk = s.p.scale(_part(s, q, k), Float32(middle_sign))
    var qi = _part(s, q, i)
    var qj = _part(s, q, j)
    var qw = _part(s, q, 3)
    if symmetric:
        a = qw
        b = qi
        c = qj
        d = qk
    else:
        a = s.p.sub(qw, qj)
        b = s.p.add(qi, qk)
        c = s.p.add(qj, qw)
        d = s.p.sub(qk, qi)
        tail_sign = Float32(middle_sign)
    var second = _middle(s, a, b, c, d)
    return _three(s, a, b, c, d, extrinsic, tail_sign, second, degrees)


def _middle(mut s: RuleStatement, a: Int, b: Int, c: Int, d: Int) raises -> Int:
    """2 atan2(sqrt(c^2 + d^2), sqrt(a^2 + b^2)) as it moves."""
    var above = s.p.sqrt(s.p.add(s.p.mul(c, c), s.p.mul(d, d)))
    var under = s.p.sqrt(s.p.add(s.p.mul(a, a), s.p.mul(b, b)))
    return s.p.scale(_angle(s, above, under), Float32(2))


def _three(mut s: RuleStatement, a: Int, b: Int, c: Int, d: Int, extrinsic: Bool, tail_sign: Float32, second: Int,
           degrees: Bool) raises -> Int:
    var half_sum = _angle(s, b, a)
    var half_difference = _angle(s, d, c)
    var head = s.p.sub(half_sum, half_difference)
    var tail = s.p.scale(s.p.add(half_sum, half_difference), tail_sign)
    var y = s.p.join([head if extrinsic else tail, second, tail if extrinsic else head], -1)
    return s.p.scale(y, _RADIAN) if degrees else y


def _mean_of(mut s: RuleStatement, q: Int, answer: Int) raises -> Int:
    var weighed = q
    var w = s.arg(String("weights"))
    if w >= 0:
        weighed = s.p.mul(q, s.p.reshape(w, [s.p.dim(q, 0), 1]))
    var k = s.p.matmul(s.p.transpose(q), weighed)
    return _greatest(s, k, answer)


def _aligned(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var a = s.arg(String("a"))
    var b = s.arg(String("b"))
    if a < 0 or b < 0 or s.p.rank(a) != 2 or s.p.rank(b) != 2 or s.p.dim(a, 0) < 2 or call.output > 1:
        return -1
    var weighed = a
    var w = s.arg(String("weights"))
    if w >= 0:
        weighed = s.p.mul(a, s.p.reshape(w, [s.p.dim(a, 0), 1]))
    var m = s.p.reshape(s.p.matmul(s.p.transpose(weighed), b), [9])
    var e = List[Int]()
    for k in range(9):  # small-loop(the matrix' numbers)
        e.append(s.p.narrow(m, 0, k, 1))
    # q' K q = the sum of B_ij R_ij(q)
    var signs: List[Float32] = [1.0, -1.0, -1.0, -1.0, 1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0]
    var diagonal = List[Int]()
    for k in range(4):  # small-loop(x, y, z, w)
        var x = s.p.scale(e[0], signs[3 * k])
        var y = s.p.scale(e[4], signs[3 * k + 1])
        var z = s.p.scale(e[8], signs[3 * k + 2])
        diagonal.append(s.p.add(s.p.add(x, y), z))
    var xy = s.p.add(e[1], e[3])
    var xz = s.p.add(e[2], e[6])
    var yz = s.p.add(e[5], e[7])
    var xw = s.p.sub(e[7], e[5])
    var yw = s.p.sub(e[2], e[6])
    var zw = s.p.sub(e[3], e[1])
    var k = s.p.reshape(s.p.join([diagonal[0], xy, xz, xw, xy, diagonal[1], yz, yw, xz, yz, diagonal[2], zw, xw, yw, zw,
                                  diagonal[3]], 0), [4, 4])
    if call.output == 0:
        return _greatest(s, k, s.answer)
    # the root of what the lengths leave of twice the greatest eigenvalue, whose derivative is q' dK q
    var lengths = s.total(s.p.mul(weighed, a))
    var others = b
    if w >= 0:
        others = s.p.mul(b, s.p.reshape(w, [s.p.dim(b, 0), 1]))
    lengths = s.p.add(lengths, s.total(s.p.mul(others, b)))
    var values = s.call(String("linalg.eigvalsh"), [String("a")], [k], [4])
    var most = s.p.narrow(values, 0, 3, 1)
    return s.p.sqrt(s.p.sub(lengths, s.p.scale(most, Float32(2))))


def _slerp(mut s: RuleStatement) raises -> Int:
    var times = s.arg(String("times"))
    var q = s.arg(String("rotations"))
    var t = s.arg(String("t"))
    if times < 0 or q < 0 or t < 0 or s.p.rank(times) != 1 or s.p.rank(q) != 2:
        return -1
    var n = s.p.dim(times, 0)
    var m = s.p.shapes[t].count()
    var asked = s.p.reshape(t, [m, 1])
    # the piece of each time: how many inner times are not above it
    var place = s.p.full([m], Float32(0))
    if n > 2:
        var inner = s.p.reshape(s.p.narrow(times, 0, 1, n - 2), [1, n - 2])
        var past = s.p.compare(RULE_GE, asked, inner)
        place = s.p.reshape(s.p.sum(past, [1]), [m])
    var later = s.p.add(place, s.p.number(place, Float32(1)))
    var t0 = s.p.reshape(_index(s.p, times, [place], [m]), [m, 1])
    var t1 = s.p.reshape(_index(s.p, times, [later], [m]), [m, 1])
    var before = _index(s.p, q, [place], [m])
    var after = _index(s.p, q, [later], [m])
    var share = s.p.div(s.p.sub(asked, t0), s.p.sub(t1, t0))
    var turn = _to_rotvec(s, _product(s, _inverse(s, before), after))
    return _product(s, before, _of_rotvec(s, s.p.mul(turn, share)))


# ------------------------------------------------------------------------------------------------ the spline
# (the calculus of a rotation vector v, S x = v x x: astro/rotation_math.mojo, whose coefficients these are, by their series below an
# angle of 1)
def _rate_of(mut s: RuleStatement, v: Int, d: Int) raises -> Int:
    """The angular rate of a rotation vector v that moves by d: (I - k1 S + k2 S S) d."""
    var a2 = _dot(s, v, v)
    var once = _cross(s, v, d)
    var twice = _cross(s, v, once)
    var names: List[String] = [String("a")]
    var k1 = s.formula(
        String("N=sqrt(where(lt(a,1),1,a));where(lt(a,1),0.5-a*(0.041666666666666664-a*(0.001388888888888889-a*(0.0000248015873015873-")
        + "a*0.00000027557319223985893))),(1-cos(N))/where(lt(a,1),1,a))", names, [a2])
    var k2 = s.formula(
        String("N=sqrt(where(lt(a,1),1,a));where(lt(a,1),0.16666666666666666-a*(0.008333333333333333-a*(0.0001984126984126984-")
        + "a*(0.0000027557319223985893-a*0.000000025052108385441720))),(N-sin(N))/(N*where(lt(a,1),1,a)))", names, [a2])
    return s.p.add(s.p.sub(d, s.p.mul(once, k1)), s.p.mul(twice, k2))


def _vector_rate(mut s: RuleStatement, v: Int, w: Int) raises -> Int:
    """Its inverse, how v moves under the angular rate w: (I + S / 2 + k S S) w."""
    var a2 = _dot(s, v, v)
    var once = _cross(s, v, w)
    var twice = _cross(s, v, once)
    var k = s.formula(
        String("N=sqrt(where(lt(a,0.25),1,a));where(lt(a,0.25),0.08333333333333333+a*(0.001388888888888889+a*0.00003306878306878307),")
        + "(1-0.5*N*cos(0.5*N)/sin(0.5*N))/where(lt(a,0.25),1,a))", [String("a")], [a2])
    return s.p.add(s.p.add(w, s.p.scale(once, Float32(0.5))), s.p.mul(twice, k))


def _rest_of(mut s: RuleStatement, v: Int, d: Int) raises -> Int:
    """The part of the angular acceleration that is quadratic in v's derivative d."""
    var a2 = _dot(s, v, v)
    var along = _dot(s, v, d)
    var once = _cross(s, v, d)
    var names: List[String] = [String("a")]
    var k1 = s.formula(
        String("N=sqrt(where(lt(a,1),1,a));A=where(lt(a,1),1,a);where(lt(a,1),0.08333333333333333-a*(0.005555555555555556-")
        + "a*(0.00014880952380952382-a*(0.0000022045855379188714-a*0.000000020876756987868100))),(2*(1-cos(N))-N*sin(N))/(A*A))",
        names, [a2])
    var k2 = s.formula(
        String("N=sqrt(where(lt(a,1),1,a));A=where(lt(a,1),1,a);where(lt(a,1),-0.016666666666666666+a*(0.0007936507936507937-")
        + "a*(0.000016534391534391536-a*(0.00000020041687508354176-a*0.0000000016059043836821613))),(3*sin(N)-2*N-N*cos(N))/(A*A*N))",
        names, [a2])
    var k3 = s.formula(
        String("N=sqrt(where(lt(a,1),1,a));where(lt(a,1),0.16666666666666666-a*(0.008333333333333333-a*(0.0001984126984126984-")
        + "a*(0.0000027557319223985893-a*0.000000025052108385441720))),(N-sin(N))/(N*where(lt(a,1),1,a)))", names, [a2])
    var first = s.p.add(s.p.mul(once, k1), s.p.mul(_cross(s, v, once), k2))
    return s.p.add(s.p.mul(first, along), s.p.mul(_cross(s, d, once), k3))


def _unit_rows(mut s: RuleStatement, rows: Int, k: Int) raises -> Int:
    """The unit vector k, `rows` times over."""
    var one = s.p.full([rows, 1], Float32(1))
    return s.p.pad(one, 1, k, 2 - k)


def _placed_blocks(mut s: RuleStatement, columns: List[Int], rows: Int, first_row: Int, first_column: Int) raises -> Int:
    """The matrix of order 3 `rows` with 3 x 3 blocks, the k-th at block row first_row + k and block column first_column + k; columns[c]
    (blocks, 3) the blocks' column c."""
    var blocks = s.p.dim(columns[0], 0)
    var made = s.p.full([3 * rows, 3 * rows], Float32(0))
    var count = s.p.scale(_counting(s.p, blocks), Float32(3))
    var down = s.p.add(s.p.reshape(count, [blocks, 1]), s.p.reshape(_counting(s.p, 3), [1, 3]))
    for c in range(3):  # small-loop(a block's columns)
        var i = s.p.add(down, s.p.full([1, 1], Float32(3 * first_row)))
        var j = s.p.add(s.p.reshape(count, [blocks, 1]), s.p.full([1, 1], Float32(3 * first_column + c)))
        made = s.p.add(made, _add_at(s.p, [3 * rows, 3 * rows], [i, j], [blocks, 3], columns[c]))
    return made


def _spline(mut s: RuleStatement) raises -> Int:
    """The coefficients (3, n - 1, 3): astro/rotation_run.mojo `spline_of`."""
    var times = s.arg(String("times"))
    var q = s.arg(String("rotations"))
    if times < 0 or q < 0 or s.p.rank(times) != 1 or s.p.rank(q) != 2 or s.p.dim(times, 0) < 2:
        return -1
    var segments = s.p.dim(times, 0) - 1
    var rows = segments - 1
    var dt = s.p.reshape(s.p.sub(s.p.narrow(times, 0, 1, segments), s.p.narrow(times, 0, 0, segments)), [segments, 1])
    var over = s.p.reciprocal(dt)
    var v = _to_rotvec(s, _product(s, _inverse(s, s.p.narrow(q, 0, 0, segments)), s.p.narrow(q, 0, 1, segments)))
    var straight = s.p.mul(v, over)  # the rates where nothing is asked to be smooth: the first and the last stay so
    var starts = s.p.narrow(straight, 0, 0, 1)
    var ends = s.p.narrow(straight, 0, segments - 1, 1)
    if rows > 0:
        # the rates at the inner times, off the answer: a segment's linear coefficient is the rate at its start
        var linear = s.p.reshape(s.p.narrow(s.answer, 0, 2, 1), [segments, 3])
        var r = s.hold(s.p.narrow(linear, 0, 1, rows))
        var v0 = s.p.narrow(v, 0, 0, rows)
        var v1 = s.p.narrow(v, 0, 1, rows)
        var over0 = s.p.narrow(over, 0, 0, rows)
        var over1 = s.p.narrow(over, 0, 1, rows)
        var low = starts
        var high = ends
        if rows > 1:
            low = s.p.join([starts, s.p.narrow(r, 0, 0, rows - 1)], 0)
            high = s.p.join([s.p.narrow(r, 0, 1, rows - 1), ends], 0)
        # F(r) = 2 / h0 rate(v0) r_before + 4 (1 / h0 + 1 / h1) r + 2 / h1 dot(v1) r_after - 6 (v0 / h0^2 + v1 / h1^2) + rest(v0, dot(v0) r)
        var middle = s.p.scale(s.p.add(over0, over1), Float32(4))
        var dot = _vector_rate(s, v0, r)
        var left = s.p.mul(_rate_of(s, v0, low), s.p.scale(over0, Float32(2)))
        var right = s.p.mul(_vector_rate(s, v1, high), s.p.scale(over1, Float32(2)))
        var pull = s.p.add(s.p.mul(v0, s.p.mul(over0, over0)), s.p.mul(v1, s.p.mul(over1, over1)))
        var whole = s.p.add(s.p.add(left, right), s.p.mul(middle, r))
        whole = s.p.add(s.p.sub(whole, s.p.scale(pull, Float32(6))), _rest_of(s, v0, dot))
        # dF / dr, still: the blocks' columns are what the unit vectors give; the quadratic part's slope is half a difference, exactly
        var still0 = s.hold(v0)
        var still1 = s.hold(v1)
        var still_dot = s.hold(dot)
        var before = List[Int]()
        var on = List[Int]()
        var after = List[Int]()
        for c in range(3):  # small-loop(a block's columns)
            var unit = _unit_rows(s, rows, c)
            before.append(s.p.mul(_rate_of(s, still0, unit), s.p.scale(s.hold(over0), Float32(2))))
            after.append(s.p.mul(_vector_rate(s, still1, unit), s.p.scale(s.hold(over1), Float32(2))))
            var moved = _vector_rate(s, still0, unit)
            var more = _rest_of(s, still0, s.p.add(still_dot, moved))
            var less = _rest_of(s, still0, s.p.sub(still_dot, moved))
            on.append(s.p.add(s.p.mul(unit, s.hold(middle)), s.p.scale(s.p.sub(more, less), Float32(0.5))))
        var system = _placed_blocks(s, on, rows, 0, 0)
        if rows > 1:
            var lower = List[Int]()
            var upper = List[Int]()
            for c in range(3):  # small-loop(as above)
                lower.append(s.p.narrow(before[c], 0, 1, rows - 1))
                upper.append(s.p.narrow(after[c], 0, 0, rows - 1))
            system = s.p.add(system, s.p.add(_placed_blocks(s, lower, rows, 1, 0), _placed_blocks(s, upper, rows, 0, 1)))
        var inverse = s.p.call(String("linalg.inv"), [s.hold(system)], String("\"a\": {\"@input\": 0}"), [3 * rows, 3 * rows])
        var step = s.p.matmul(inverse, s.p.reshape(s.p.sub(whole, s.hold(whole)), [3 * rows, 1]))
        var rates = s.p.sub(r, s.p.reshape(step, [rows, 3]))
        starts = s.p.join([starts, rates], 0)
        ends = s.p.join([rates, ends], 0)
    # the cubic, the square and the linear coefficient of a segment
    var slope = _vector_rate(s, v, ends)
    var cubic = s.p.add(s.p.add(s.p.scale(straight, Float32(-2)), starts), slope)
    var square = s.p.sub(s.p.sub(s.p.scale(straight, Float32(3)), s.p.scale(starts, Float32(2))), slope)
    var parts: List[Int] = [s.p.mul(cubic, s.p.mul(over, over)), s.p.mul(square, over), starts]
    return s.p.reshape(s.p.join(parts, 0), [3, segments, 3])


def _spline_at(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var times = s.arg(String("times"))
    var q = s.arg(String("rotations"))
    var coeff = s.arg(String("coeff"))
    var t = s.arg(String("t"))
    var order = call.whole("order", 0)
    if times < 0 or q < 0 or coeff < 0 or t < 0 or s.p.rank(times) != 1 or s.p.rank(q) != 2 or s.p.rank(coeff) != 3:
        return -1
    var n = s.p.dim(times, 0)
    var m = s.p.shapes[t].count()
    if n < 2 or m < 1:
        return -1
    var asked = s.p.reshape(t, [m, 1])
    var place = s.p.full([m], Float32(0))  # the piece of each time: how many inner times are not above it
    if n > 2:
        var inner = s.p.reshape(s.p.narrow(times, 0, 1, n - 2), [1, n - 2])
        place = s.p.reshape(s.p.sum(s.p.compare(RULE_GE, asked, inner), [1]), [m])
    var h = s.p.sub(asked, s.p.reshape(_index(s.p, times, [place], [m]), [m, 1]))
    var c = List[Int]()
    for k in range(3):  # small-loop(the three coefficients)
        c.append(_index(s.p, coeff, [s.p.full([m], Float32(k)), place], [m]))
    var v = s.p.mul(s.p.add(s.p.mul(s.p.add(s.p.mul(c[0], h), c[1]), h), c[2]), h)
    if order == 0:
        return s.shaped(_product(s, _index(s.p, q, [place], [m]), _of_rotvec(s, v)), call.out_shape)
    var dot = s.p.add(s.p.mul(s.p.add(s.p.mul(c[0], s.p.scale(h, Float32(3))), s.p.scale(c[1], Float32(2))), h), c[2])
    if order == 1:
        return s.shaped(_rate_of(s, v, dot), call.out_shape)
    var dots = s.p.add(s.p.mul(c[0], s.p.scale(h, Float32(6))), s.p.scale(c[1], Float32(2)))
    return s.shaped(s.p.add(_rate_of(s, v, dots), _rest_of(s, v, dot)), call.out_shape)


# ------------------------------------------------------------------------------------------------ rigid transforms
def _exp_of(mut s: RuleStatement, m: Int) raises -> List[Int]:
    """The exponential coordinates of a transform: the rotation vector and the translation part."""
    var r = _to_rotvec(s, _quat_of(s, _turn_of(s, m)))
    var made: List[Int] = [r, _screwed(s, r, _move_of(s, m), True)]
    return made^


def _from_exp(mut s: RuleStatement, r: Int, u: Int) raises -> Int:
    return _rigid(s, _matrix_of(s, _of_rotvec(s, r)), _screwed(s, r, u, False))


def _turned_back(mut s: RuleStatement, m: Int) raises -> Int:
    """The inverse transform: R', -R' t."""
    var turned = s.p.transpose(_turn_of(s, m))
    return _rigid(s, turned, s.p.scale(_apply(s, turned, _move_of(s, m), False), Float32(-1)))


def _transforms(call: RuleCall, mut s: RuleStatement, name: String) raises -> Int:
    if call.output != 0 and name != "as_components":
        return -1
    if name == "from_rotation":
        var q = s.arg(String("rotation"))
        if q < 0:
            return -1
        return _rigid(s, _matrix_of(s, q), s.p.scale(_vector(s, q), Float32(0)))
    if name == "from_translation" or name == "from_components":
        var t = s.arg(String("translation"))
        if t < 0:
            return -1
        if name == "from_translation":
            return _rigid(s, s.p.pattern(3, RULE_EQ), t)
        var q = s.arg(String("rotation"))
        return -1 if q < 0 else _rigid(s, _matrix_of(s, q), t)
    if name == "from_exp_coords":
        var e = s.arg(String("exp_coords"))
        return -1 if e < 0 else _from_exp(s, s.p.narrow(e, -1, 0, 3), s.p.narrow(e, -1, 3, 3))
    if name == "from_dual_quat":
        return _from_dual(call, s)
    if name == "concatenate":
        var parts = s.items(String("transforms"))
        return _together(s, parts, 2)
    var m = s.arg(String("matrix"))
    if m < 0:
        return -1
    if name == "from_matrix":
        if not call.truth("normalize", True):
            return s.p.add(m, s.p.number(m, Float32(0)))
        return _rigid(s, _matrix_of(s, _quat_of(s, _turn_of(s, m))), _move_of(s, m))
    if name == "as_exp_coords":
        var e = _exp_of(s, m)
        return s.p.join(e, -1)
    if name == "as_dual_quat":
        var q = _quat_of(s, _turn_of(s, m))
        var t = _move_of(s, m)
        var pure = _made_of(s, t, s.p.scale(_part(s, t, 0), Float32(0)))
        var dual = s.p.scale(_product(s, pure, q), Float32(0.5))
        if call.truth("scalar_first", False):
            q = _reordered(s, q, False)
            dual = _reordered(s, dual, False)
        return s.p.join([q, dual], -1)
    if name == "as_components":
        if call.output == 0:
            return _move_of(s, m)
        return _quat_of(s, _turn_of(s, m)) if call.output == 1 else -1
    if name == "multiply":
        var other = s.arg(String("other"))
        return -1 if other < 0 else s.p.matmul(m, other)
    if name == "inv":
        return _turned_back(s, m)
    if name == "power":
        # (the function's own cases, astro/rotation_body.mojo RT_RIGID_POWER: the identity, the transform itself, its inverse)
        var n = call.real("n", 1.0)
        if n == 0.0:
            return s.p.scale(m, Float32(0))
        if n == 1.0:
            return s.p.add(m, s.p.number(m, Float32(0)))
        if n == -1.0:
            return _turned_back(s, m)
        var e = _exp_of(s, m)
        return _from_exp(s, s.p.scale(e[0], Float32(n)), s.p.scale(e[1], Float32(n)))
    if name == "apply":
        var v = s.arg(String("vector"))
        if v < 0:
            return -1
        var r = _turn_of(s, m)
        var t = _move_of(s, m)
        if call.truth("inverse", False):
            return _apply(s, r, s.p.sub(v, t), True)
        return s.p.add(_apply(s, r, v, False), t)
    if name == "mean" and s.arg(String("axis")) < 0 and call.at("axis") < 0:
        var count = s.p.shapes[m].count() // 16
        var rows = s.p.reshape(m, [count, 4, 4])
        var q = _quat_of(s, _turn_of(s, rows))
        var turn = s.p.call(String("spatial.transform.rotation_from_matrix"), [_turn_of(s, s.p.reshape(s.answer, [1, 4, 4]))],
                            String("\"matrix\": {\"@input\": 0}"), [1, 4])
        var best = _mean_of(s, q, s.hold(turn))
        var t = _move_of(s, rows)
        var middle: Int
        var w = s.arg(String("weights"))
        if w < 0:
            middle = s.mean(t, [0])
        else:
            var column = s.p.reshape(w, [count, 1])
            middle = s.p.div(s.p.sum(s.p.mul(t, column), [0]), s.p.reshape(s.total(w), [1, 1]))
        return _rigid(s, s.p.reshape(_matrix_of(s, best), [3, 3]), s.p.line(middle))
    return -1


def _from_dual(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The transform of (q, d): both over q's length, d without its part along q, and the translation twice the vector of
    d q^-1."""
    var given = s.arg(String("dual_quat"))
    if given < 0:
        return -1
    var q = s.p.narrow(given, -1, 0, 4)
    var d = s.p.narrow(given, -1, 4, 4)
    if call.truth("scalar_first", False):
        q = _reordered(s, q, True)
        d = _reordered(s, d, True)
    var length = s.p.sqrt(_dot(s, q, q))
    var unit = s.p.div(q, length)
    var over = s.p.div(d, length)
    var along = _dot(s, unit, over)
    var clean = s.p.sub(over, s.p.mul(unit, along))
    var t = s.p.scale(_vector(s, _product(s, clean, _inverse(s, unit))), Float32(2))
    return _rigid(s, _matrix_of(s, unit), t)
