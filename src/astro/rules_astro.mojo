# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DERIVATIVE RULES OF astro's MAPS (lane w919, 2026-12-25; moved here unchanged from autograd/function_rules_maps.mojo by
lane w1110c), written with the rule kit and answered by astro/rule_rows_astro.mojo:

  attitude   the quaternions' product, turn, matrix, angles and slerp (astro/attitude.mojo): a rotation's gradients are
             rotations and quaternion products, asked of the functions themselves
  frames     geodetic, Earth-fixed, inertial and local frames, the two distances, the state of an orbit's elements
             (astro/geodesy.mojo, astro/orbit.mojo): the answer is an expression of the arguments, read and differentiated by
             autograd/function_rules_expr.mojo (`_formula`)

The guard refuses in words, before a gradient is written: a rotation in gimbal lock, two rotations a half turn apart, a
quaternion of 0, a point on the Earth's axis, two points that coincide or are antipodes.

WIDTHS. The session's: float32 between the nodes. The nodes compute in the functions' own widths.

CARE: once per node, output and set of shapes; the loops are over arguments, angles and axes. Nothing runs per call or per
element. State: none. Unsafe memory operations: none."""
from autograd.function_rule_calls import _entry, rule_reads_all
from autograd.function_rule_kit import RuleProgram, RuleCall, RuleBuild, RULE_EQ, RULE_GE, RULE_LE
from autograd.function_rule_steps import _formula, _spread

#: the rules' numbers (the maps' range, 8970 .. 8988, is cut between the families the maps went to)
comptime FN_RULE_ATTITUDE = 8973  # quaternions, matrices, Euler angles
comptime FN_RULE_FRAME = 8974     # frames, geodesy, elements

# session operation codes the kit has no method for (autograd/ops_api.mojo OPS_*; not imported: the session's unit compiles no
# rule)
comptime _OP_SIN = 61
comptime _OP_COS = 62

comptime _DEG = Float32(0.017453292519943295)
comptime _RAD = Float32(57.29577951308232)


def fn_astro_find(name: String) raises -> Int:
    """The rule of the function `name`, -1 for none here. Once per function node per session."""
    if not name.startswith("astro."):
        return -1
    if name.startswith("astro.quaternion_") or name == "astro.matrix_to_quaternion" or name == "astro.euler_to_quaternion":
        return FN_RULE_ATTITUDE
    if (name == "astro.geodetic2ecef" or name == "astro.ecef2geodetic" or name == "astro.ecef2enu"
            or name == "astro.ecef2ned" or name == "astro.geodetic2enu" or name == "astro.geodetic2ned"
            or name == "astro.enu2ecef" or name == "astro.ned2ecef" or name == "astro.enu2geodetic"
            or name == "astro.ned2geodetic" or name == "astro.eci_to_ecef" or name == "astro.ecef_to_eci"
            or name == "astro.earth_rotation_angle" or name == "astro.haversine_distance"
            or name == "astro.vincenty_inverse" or name == "astro.kepler_to_state"):
        return FN_RULE_FRAME
    return -1


def fn_astro_words(name: String) raises -> String:
    """What the rule of `name` serves, for a refusal; empty: nothing to add. Error path only."""
    if name == "astro.vincenty_inverse":
        return String(". Its rule serves the distance, in the two points: the azimuths turn with the geodesic's reduced "
                      "length, which no function of the library answers")
    return String("")


def fn_astro_rule(rule: Int, call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """The programs of `rule` for this node into `r`; False: no rule for these arguments."""
    if not rule_reads_all(call):
        return False
    return _attitude(call, r) if rule == FN_RULE_ATTITUDE else _frame(call, r)


# ================================================================================================ expressions
def _give_formula(call: RuleCall, mut r: RuleBuild, text: String, names: List[String], values: List[Int],
                  scales: Float32) raises:
    """The gradient of each array argument named in `names` that needs one, items of one number each: the derivative of the
    one expression `text`, which holds the incoming gradient, times `scales` for an angle (`_is_angle`)."""
    var by = List[String]()
    var to = List[Int]()
    for k in range(len(names)):  # small-loop(the expression's names)
        var i = call.array(names[k])
        if r.wants(i):
            by.append(names[k].copy())
            to.append(i)
    if len(by) == 0:
        return
    var made = _formula(r.backward, text, names, values, by)
    for k in range(len(by)):  # small-loop(the served arguments)
        _give_items(call, r, to[k], r.backward.scale(made[k], scales) if _is_angle(by[k]) else made[k])


def _items_of(call: RuleCall) -> Int:
    """How many items a call of astro has: the most any argument of one number an item has."""
    var most = 1
    for j in range(len(call.array_keys)):  # small-loop(the node's array arguments)
        most = max(most, call.in_shapes[call.array_inputs[j]].count())
    return most


def _give_items(call: RuleCall, mut r: RuleBuild, i: Int, v: Int) raises:
    """`give` of one number an item (or one for all of them) to input i, whose items are its elements in their order."""
    if not r.wants(i):
        return
    _items_sum(r, i, _spread(r.backward, v, [_items_of(call), 1]), 1)


def _is_angle(name: String) -> Bool:
    """An argument of astro that is an angle in the call's unit."""
    return (name.startswith("lat") or name.startswith("lon") or name == "inc" or name == "raan" or name == "argp"
            or name == "nu")


# ================================================================================================ astro: attitude
def _quat(mut p: RuleProgram, a: Int, b: Int) raises -> Int:
    """The library's quaternion product of (items, 4) values, (x, y, z, w)."""
    return p.call(String("astro.quaternion_multiply"), [a, b], String("\"p\": {\"@input\": 0}, \"q\": {\"@input\": 1}"),
                  [max(p.dim(a, 0), p.dim(b, 0)), 4])


def _turn(mut p: RuleProgram, q: Int, v: Int, inverse: Bool) raises -> Int:
    return p.call(String("astro.quaternion_rotate"), [q, v],
                  String("\"q\": {\"@input\": 0}, \"vectors\": {\"@input\": 1}, \"inverse\": ")
                  + ("true" if inverse else "false"), [max(p.dim(q, 0), p.dim(v, 0)), 3])


def _conjugate(mut p: RuleProgram, q: Int) raises -> Int:
    var vector = p.scale(p.narrow(q, -1, 0, 3), Float32(-1))
    return p.join([vector, p.narrow(q, -1, 3, 1)], -1)


def _pure(mut p: RuleProgram, v: Int) raises -> Int:
    """A vector as a quaternion of scalar part 0."""
    return p.pad(v, -1, 0, 1)


def _scalar_last(mut p: RuleProgram, q: Int, first: Bool) raises -> Int:
    if not first:
        return q
    return p.join([p.narrow(q, -1, 1, 3), p.narrow(q, -1, 0, 1)], -1)


def _scalar_back(mut p: RuleProgram, q: Int, first: Bool) raises -> Int:
    if not first:
        return q
    return p.join([p.narrow(q, -1, 3, 1), p.narrow(q, -1, 0, 3)], -1)


def _rows(mut p: RuleProgram, v: Int, width: Int) raises -> Int:
    """v as (items, width)."""
    return p.reshape(v, [p.shapes[v].count() // width, width])


def _items_sum(mut r: RuleBuild, i: Int, v: Int, width: Int) raises:
    """`give` of (items, width) to an input of one item, or of as many."""
    var g = v
    if r.forward.shapes[i].count() == width and r.backward.dim(g, 0) != 1:
        g = r.backward.sum(g, [0])
    r.give(i, r.backward.reshape(g, r.forward.shapes[i].dims()))


def _basis(mut p: RuleProgram, axis: Int) raises -> Int:
    """The unit vector of an axis, (1, 3)."""
    var one = p.full([1, 1], Float32(1))
    return p.pad(one, 1, axis, 2 - axis)


def _about(mut p: RuleProgram, q: Int, v: Int, g: Int, y: Int, inverse: Bool) raises -> Int:
    """The gradient in q of <g, y>, y the vector v turned by q / |q|: y |q|^2 = q v q*, bilinear in q, so it is
    -2 (g q v + q <g, y>) / |q|^2 (turned backwards: v q g for g q v)."""
    var left = _pure(p, v if inverse else g)
    var right = _pure(p, g if inverse else v)
    var product = _quat(p, _quat(p, left, q), right)
    var along = p.sum(p.mul(g, y), [1])
    var total = p.add(product, p.mul(q, along))
    var size = p.sum(p.mul(q, q), [1])
    return p.scale(p.div(total, size), Float32(-2))


def _euler_axes(mut p: RuleProgram, sequence: String, angles: Int, q: Int, degrees: Bool) raises -> List[Int]:
    """The axis each angle of the sequence turns about, in the outer frame, (items or 1, 3), in the angles' order. Applied
    from the outside in, the first axis is its own, the last one is turned by the whole rotation q, and one between by the
    first elementary rotation. An intrinsic sequence (upper case) stands in that order, an extrinsic one in the other."""
    var view = sequence.as_bytes()
    var count = len(view)
    var extrinsic = Int(view[0]) >= ord("a")
    var base = ord("x") if extrinsic else ord("X")
    var turned = List[Int](length=count, fill=-1)
    for place in range(count):  # small-loop(at most three angles)
        var k = count - 1 - place if extrinsic else place
        var axis = _basis(p, Int(view[k]) - base)
        if place == 0:
            turned[k] = axis
        elif place == count - 1:
            turned[k] = _turn(p, q, axis, False)
        else:
            var outer = count - 1 if extrinsic else 0
            var letters: List[String] = [String("x"), String("y"), String("z")]
            var angle = p.line(p.narrow(angles, 1, outer, 1))  # (items,): of a column the function answers (items, 1, 4)
            var first = p.call(String("astro.euler_to_quaternion"), [angle],
                               String("\"seq\": \"") + letters[Int(view[outer]) - base] + "\", \"angles\": {\"@input\": 0}"
                               + ", \"degrees\": " + ("true" if degrees else "false"), [p.dim(angles, 0), 4])
            turned[k] = _turn(p, first, axis, False)
    return turned^


def _attitude(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var name = call.name.copy()
    var first = call.truth("scalar_first", False)
    if name == "astro.quaternion_multiply":
        # <g, p q> = <g q*, p> = <p* g, q>
        var ip = call.array("p")
        var iq = call.array("q")
        if ip < 0 or iq < 0:
            return False
        var a = r.keep_input(ip) if r.wants(iq) else -1
        var b = r.keep_input(iq) if r.wants(ip) else -1
        var g = _scalar_last(r.backward, _rows(r.backward, r.gradient(), 4), first)
        if r.wants(ip):
            b = _scalar_last(r.backward, _rows(r.backward, r.backward.values(b, call.in_ids[iq]), 4), first)
            var dp = _quat(r.backward, g, _conjugate(r.backward, b))
            _items_sum(r, ip, _scalar_back(r.backward, dp, first), 4)
        if r.wants(iq):
            a = _scalar_last(r.backward, _rows(r.backward, r.backward.values(a, call.in_ids[ip]), 4), first)
            var dq = _quat(r.backward, _conjugate(r.backward, a), g)
            _items_sum(r, iq, _scalar_back(r.backward, dq, first), 4)
        return True
    if name == "astro.quaternion_rotate":
        var iq = call.array("q")
        var iv = call.array("vectors")
        if iq < 0 or iv < 0:
            return False
        r.refuse_answer(False, String("a quaternion is 0, or an argument is not finite"))
        var inverse = call.truth("inverse", False)
        var q = r.keep_input(iq)
        var v = r.keep_input(iv) if r.wants(iq) else -1
        var y = r.keep_answer() if r.wants(iq) else -1
        var g = _rows(r.backward, r.gradient(), 3)
        q = _scalar_last(r.backward, _rows(r.backward, r.backward.values(q, call.in_ids[iq]), 4), first)
        if r.wants(iv):
            _items_sum(r, iv, _turn(r.backward, q, g, not inverse), 3)
        if r.wants(iq):
            v = _rows(r.backward, r.backward.values(v, call.in_ids[iv]), 3)
            var dq = _about(r.backward, q, v, g, _rows(r.backward, y, 3), inverse)
            _items_sum(r, iq, _scalar_back(r.backward, dq, first), 4)
        return True
    if name == "astro.quaternion_to_matrix":
        # column j of the matrix is the j-th unit vector turned
        r.refuse_answer(False, String("a quaternion is 0, or an argument is not finite"))
        var q = r.keep_input(0)
        var y = r.keep_answer()
        var g = r.gradient()
        var items = r.backward.shapes[g].count() // 9
        q = _scalar_last(r.backward, _rows(r.backward, q, 4), first)
        g = r.backward.reshape(g, [items, 3, 3])
        y = r.backward.reshape(y, [items, 3, 3])
        var total = -1
        for j in range(3):  # small-loop(the matrix's columns)
            var gj = r.backward.reshape(r.backward.narrow(g, 2, j, 1), [items, 3])
            var yj = r.backward.reshape(r.backward.narrow(y, 2, j, 1), [items, 3])
            var part = _about(r.backward, q, _basis(r.backward, j), gj, yj, False)
            total = part if total < 0 else r.backward.add(total, part)
        _items_sum(r, 0, _scalar_back(r.backward, total, first), 4)
        return True
    if name == "astro.matrix_to_quaternion":
        return _from_matrix(call, r, first)
    if name == "astro.quaternion_slerp":
        return _slerp(call, r, first)
    var sequence = call.text("seq", String(""))
    var many = sequence.byte_length()
    if many < 1 or many > 3:
        return False
    var degrees = call.truth("degrees", False)
    if name == "astro.euler_to_quaternion":
        # dq = (u_k / 2) q for a small turn of angle k about its axis u_k: d angle_k = <u_k, Im(g q*)> / 2
        var i = call.array("angles")
        if i < 0 or call.in_shapes[i].count() % many != 0:
            return False
        var angles = r.keep_input(i)
        var y = r.keep_answer()
        var g = _scalar_last(r.backward, _rows(r.backward, r.gradient(), 4), first)
        angles = _rows(r.backward, angles, many)
        var q = _scalar_last(r.backward, _rows(r.backward, y, 4), first)
        var turned = _euler_axes(r.backward, sequence, angles, q, degrees)
        var pulled = r.backward.narrow(_quat(r.backward, g, _conjugate(r.backward, q)), 1, 0, 3)
        var parts = List[Int]()
        for k in range(many):  # small-loop(at most three angles)
            parts.append(r.backward.sum(r.backward.mul(pulled, turned[k]), [1]))
        var d = r.backward.scale(r.backward.join(parts, 1), Float32(0.5) * (_DEG if degrees else Float32(1)))
        r.give(i, r.backward.reshape(d, call.in_shapes[i].dims()))
        return True
    if name != "astro.quaternion_to_euler" or many != 3:
        return False
    # The turn d phi = sum_k u_k d angle_k and d phi = 2 Im(dq q*) / |q|^2: with l the solution of U^T l = G (by cross
    # products over the determinant), the gradient of q is 2 (l q) / |q|^2. U is singular in gimbal lock: the middle angle
    # at 0 or a half turn (a sequence that returns to its first axis), or at a quarter turn
    var view = sequence.as_bytes()
    var symmetric = view[0] == view[2]
    var middle = r.guard.narrow(_rows(r.guard, 1, 3), 1, 1, 1)
    middle = r.guard.scale(middle, _DEG if degrees else Float32(1))
    var size = r.guard.abs(r.guard._unary(_OP_SIN if symmetric else _OP_COS, middle))
    var fails = r.guard.sum(r.guard.compare(RULE_LE, size, r.guard.number(size, Float32(2e-6))), [0])
    r.refuse_if(r.guard.add(fails, r.guard.sum(r.bad_answer(False), [0])),
                String("the rotation is in gimbal lock, where the first and third angles have no derivative of their own, or a "
                       "quaternion is 0"))
    var q = r.keep_input(0)
    var y = r.keep_answer()
    var g = _rows(r.backward, r.gradient(), 3)
    q = _scalar_last(r.backward, _rows(r.backward, q, 4), first)
    var turned = _euler_axes(r.backward, sequence, _rows(r.backward, y, 3), q, degrees)
    var names = List[String]()
    var values = List[Int]()
    var letters: List[String] = [String("a"), String("b"), String("c")]
    var ends: List[String] = [String("x"), String("y"), String("z")]
    for k in range(3):  # small-loop(the angles)
        names.append(String("G") + letters[k])
        values.append(r.backward.narrow(g, 1, k, 1))
        for d in range(3):  # small-loop(the axes)
            names.append(letters[k] + ends[d])
            values.append(r.backward.narrow(turned[k], 1, d, 1))
    var text = String("px=by*cz-bz*cy;py=bz*cx-bx*cz;pz=bx*cy-by*cx;qx=cy*az-cz*ay;qy=cz*ax-cx*az;qz=cx*ay-cy*ax;")
    text += "rx=ay*bz-az*by;ry=az*bx-ax*bz;rz=ax*by-ay*bx;D=ax*px+ay*py+az*pz;"
    text += "(Ga*px+Gb*qx+Gc*rx)/D&(Ga*py+Gb*qy+Gc*ry)/D&(Ga*pz+Gb*qz+Gc*rz)/D"
    var l = _formula(r.backward, text, names, values, List[String]())
    var items = r.backward.dim(g, 0)
    var column: List[Int] = [items, 1]
    var spread = r.backward.join([_spread(r.backward, l[0], column), _spread(r.backward, l[1], column),
                                  _spread(r.backward, l[2], column)], 1)
    var product = _quat(r.backward, _pure(r.backward, spread), q)
    var norm = r.backward.sum(r.backward.mul(q, q), [1])
    var dq = r.backward.scale(r.backward.div(product, norm), Float32(2) * (_RAD if degrees else Float32(1)))
    _items_sum(r, 0, _scalar_back(r.backward, dq, first), 4)
    return True


def _from_matrix(call: RuleCall, mut r: RuleBuild, first: Bool) raises -> Bool:
    """matrix_to_quaternion (astro/attitude.mojo matrix_to_quat_item): the largest of the diagonal and the trace picks which
    of the four forms is normalised. The gradient is that form's, the derivative of the numbers the function computes for a
    matrix with nine free entries."""
    var m = r.keep_input(0)
    var g = _scalar_last(r.backward, _rows(r.backward, r.gradient(), 4), first)
    m = _rows(r.backward, m, 9)
    var names = List[String]()
    var values = List[Int]()
    var by = List[String]()
    var letters: List[String] = [String("A"), String("B"), String("C"), String("D"), String("E"), String("F"), String("H"),
                                 String("I"), String("J")]
    for k in range(9):  # small-loop(the matrix's entries)
        names.append(letters[k].copy())
        by.append(letters[k].copy())
        values.append(r.backward.narrow(m, 1, k, 1))
    var parts: List[String] = [String("Gx"), String("Gy"), String("Gz"), String("Gw")]
    for k in range(4):  # small-loop(a quaternion's words)
        names.append(parts[k].copy())
        values.append(r.backward.narrow(g, 1, k, 1))
    # the matrix: A B C / D E F / H I J
    var text = String("T=A+E+J;c1=gt(E,A);m1=where(c1,E,A);c2=gt(J,m1);m2=where(c2,J,m1);c3=gt(T,m2);")
    text += "x=where(c3,I-F,where(c2,C+H,where(c1,B+D,1-T+2*A)));y=where(c3,C-H,where(c2,F+I,where(c1,1-T+2*E,D+B)));"
    text += "z=where(c3,D-B,where(c2,1-T+2*J,where(c1,I+F,H+C)));w=where(c3,1+T,where(c2,D-B,where(c1,C-H,I-F)));"
    text += "(Gx*x+Gy*y+Gz*z+Gw*w)/sqrt(x*x+y*y+z*z+w*w)"
    var made = _formula(r.backward, text, names, values, by)
    r.refuse_answer(False, String("a matrix gives no quaternion"))
    var column: List[Int] = [r.backward.dim(m, 0), 1]
    var entries = List[Int]()
    for k in range(9):  # small-loop(the matrix's entries)
        entries.append(_spread(r.backward, made[k], column))
    r.give(0, r.backward.reshape(r.backward.join(entries, 1), call.in_shapes[0].dims()))
    return True


def _slerp(call: RuleCall, mut r: RuleBuild, first: Bool) raises -> Bool:
    """quaternion_slerp (quat_slerp_item): A and B the unit quaternions, B negated when d = <A, B> < 0; above 0.9995 the
    normalised blend y = (1 - t) A + t B, else s0 A + s1 B, s0 = sin((1 - t) h) / sin h, s1 = sin(t h) / sin h, h = acos d.
    h is sqrt(1 - d^2) R_C(d^2, 1) (DLMF 19.2.17), special.elliprc's."""
    var ia = call.array("q0")
    var ib = call.array("q1")
    var it = call.array("t")
    if ia < 0 or ib < 0 or it < 0:
        return False
    # two rotations a half turn apart have two shortest arcs
    var ga = _rows(r.guard, r.guard.values(ia, call.in_ids[ia]), 4)
    var gb = _rows(r.guard, r.guard.values(ib, call.in_ids[ib]), 4)
    var dot = r.guard.sum(r.guard.mul(ga, gb), [1])
    var none = r.guard.sum(r.guard.compare(RULE_EQ, dot, r.guard.number(dot, Float32(0))), [0])
    r.refuse_if(r.guard.add(none, r.guard.sum(r.bad_answer(False), [0])),
                String("two rotations are a half turn apart, where the shortest arc jumps, or a quaternion is 0"))
    var a = r.keep_input(ia)
    var b = r.keep_input(ib)
    var t = r.keep_input(it)
    var y = r.keep_answer()
    var g = _scalar_last(r.backward, _rows(r.backward, r.gradient(), 4), first)
    ref p = r.backward
    a = _scalar_last(p, _rows(p, p.values(a, call.in_ids[ia]), 4), first)
    b = _scalar_last(p, _rows(p, p.values(b, call.in_ids[ib]), 4), first)
    t = _rows(p, p.values(t, call.in_ids[it]), 1)
    y = _scalar_last(p, _rows(p, y, 4), first)
    var na = p.sqrt(p.sum(p.mul(a, a), [1]))
    var nb = p.sqrt(p.sum(p.mul(b, b), [1]))
    a = p.div(a, na)
    b = p.div(b, nb)
    var d = p.sum(p.mul(a, b), [1])
    var side = p.sign(d)
    b = p.mul(b, side)
    d = p.mul(d, side)
    var names: List[String] = [String("d"), String("t"), String("P"), String("Q"), String("N"), String("Y")]
    var blend = p.add(p.mul(p.sub(p.number(t, Float32(1)), t), a), p.mul(t, b))
    var values: List[Int] = [d, t, p.sum(p.mul(g, a), [1]), p.sum(p.mul(g, b), [1]),
                             p.sqrt(p.sum(p.mul(blend, blend), [1])), p.sum(p.mul(g, y), [1])]
    # S = sin h; K = dL / dd through h; s0 and s1 the weights of g, k0 and k1 those of y (the blend's), W that of the other
    # unit quaternion, and dL / dt
    var text = String("L=gt(d,0.9995);S=where(L,1,sqrt((1-d)*(1+d)));h=S*elliprc(d*d,1);j=(1-t)*h;k=t*h;")
    text += "K=-((((1-t)*cos(j)*S-sin(j)*d)*P+(t*cos(k)*S-sin(k)*d)*Q)/(S*S*S));"
    text += "where(L,(1-t)/N,sin(j)/S)&where(L,t/N,sin(k)/S)&where(L,-(1-t)*Y/N,0)&where(L,-t*Y/N,0)&where(L,0,K)&"
    text += "where(L,((Q-P)-Y*Y1)/N,h*(cos(k)*Q-cos(j)*P)/S)"
    names.append(String("Y1"))
    var across = p.sub(b, a)
    values.append(p.sum(p.mul(y, across), [1]))
    var w = _formula(p, text, names, values, List[String]())
    var da = p.add(p.add(p.mul(w[0], g), p.mul(w[2], y)), p.mul(w[4], b))
    var db = p.add(p.add(p.mul(w[1], g), p.mul(w[3], y)), p.mul(w[4], a))
    # through the normalisations: (v - A <A, v>) / |q|
    da = p.div(p.sub(da, p.mul(a, p.sum(p.mul(a, da), [1]))), na)
    db = p.div(p.sub(db, p.mul(b, p.sum(p.mul(b, db), [1]))), nb)
    db = p.mul(db, side)
    _items_sum(r, ia, _scalar_back(r.backward, da, first), 4)
    _items_sum(r, ib, _scalar_back(r.backward, db, first), 4)
    _items_sum(r, it, w[5], 1)
    return True


# ================================================================================================ astro: frames
def _frame(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """Frames and geodesy (astro/geodesy.mojo, astro/orbit.mojo coe_to_rv): the answer is an expression of the arguments,
    differentiated as one. The way to geodetic coordinates is the inverse of geodetic2ecef: a step (e, n, u) of the point in
    its own local frame is a step (n / (M + h), e / ((N + h) cos lat), u) of its latitude, longitude and height."""
    var name = call.name.copy()
    var k = call.output
    if call.complex:
        return False
    var orbit = name == "astro.kepler_to_state"
    var degrees = call.truth("deg", not orbit)
    var scale = _DEG if degrees else Float32(1)
    var names = List[String]()
    var values = List[Int]()
    for j in range(len(call.array_keys)):  # small-loop(the node's array arguments)
        names.append(call.array_keys[j].copy())
        values.append(r.keep_input(call.array_inputs[j]))
    var to_geodetic = name.endswith("2geodetic")
    var others = List[Int]()  # the three geodetic answers (the ones not asked for are read from the same call)
    var azimuths = List[Int]()
    var out_dims = call.out_shape.dims()
    if to_geodetic:
        for o in range(3):  # small-loop(latitude, longitude, height)
            others.append(r.keep_answer() if o == k else r.keep_output(o, out_dims))
    if name == "astro.vincenty_inverse":
        if k != 0:
            return False
        azimuths.append(r.keep_output(1, out_dims))
        azimuths.append(r.keep_output(2, out_dims))
    # the function matches items by their order, whatever the shapes: every value is a column of items
    var g = _rows(r.backward, r.gradient(), 3 if orbit else 1)
    for j in range(len(values)):  # small-loop(the node's array arguments)
        values[j] = _rows(r.backward, r.backward.values(values[j], call.in_ids[call.array_inputs[j]]), 1)
        if _is_angle(names[j]):
            values[j] = r.backward.scale(values[j], scale)
    for o in range(len(others)):  # small-loop(as above)
        others[o] = _rows(r.backward, others[o], 1)
    for e in range(len(azimuths)):  # small-loop(the two azimuths)
        azimuths[e] = _rows(r.backward, azimuths[e], 1)
    if orbit:
        # the state's three words along a last axis: one weighted sum
        var axes: List[String] = [String("Gx"), String("Gy"), String("Gz")]
        for d in range(3):  # small-loop(the state's words)
            names.append(axes[d].copy())
            values.append(r.backward.narrow(g, 1, d, 1))
        var text = String("p=a*(1-ecc*ecc);cn=cos(nu);sn=sin(nu);co=cos(raan);so=sin(raan);cw=cos(argp);sw=sin(argp);")
        text += "ci=cos(inc);si=sin(inc);"
        if k == 0:
            text += "R=p/(1+ecc*cn);X=R*cn;Y=R*sn;"
        else:
            text += "R=sqrt(mu/p);X=-R*sn;Y=R*(ecc+cn);"
        text += "Gx*(X*(co*cw-so*sw*ci)-Y*(so*cw*ci+co*sw))+Gy*(X*(co*sw*ci+so*cw)+Y*(co*cw*ci-so*sw))+"
        text += "Gz*(X*sw*si+Y*cw*si)"
        if call.array("mu") < 0:  # (an array, one number or one an orbit, stands among the arguments above and has its slope)
            names.append(String("mu"))
            values.append(r.backward.full([1], Float32(call.real("mu", 3.986004418e14))))
        r.refuse_answer(False, String("the elements give no finite state"))
        _give_formula(call, r, text, names, values, scale)
        return True
    names.append(String("G"))
    values.append(g)
    if name == "astro.earth_rotation_angle":
        # 2 pi (1 + the rate) a day, in the day and in the fraction; the whole turns are constants
        for j in range(len(call.array_keys)):  # small-loop(the two arguments)
            _give_items(call, r, call.array_inputs[j], r.backward.scale(g, Float32(6.300387486754831)))
        return True
    if name == "astro.eci_to_ecef" or name == "astro.ecef_to_eci":
        var ahead = name == "astro.eci_to_ecef"
        var text = String("G*z")
        if k == 0:
            text = String("G*(x*cos(era)+y*sin(era))") if ahead else String("G*(x*cos(era)-y*sin(era))")
        elif k == 1:
            text = String("G*(y*cos(era)-x*sin(era))") if ahead else String("G*(y*cos(era)+x*sin(era))")
        _give_formula(call, r, text, names, values, scale)
        return True
    if name == "astro.haversine_distance":
        # 2 R asin(sqrt(h)): d = R dh / sqrt(h (1 - h))
        var radius = Float32(call.real("radius", 6371008.8))
        var answer = r.guard.line(r.n)
        var far = r.guard.compare(RULE_GE, answer, r.guard.number(answer, radius * Float32(3.1415)))
        r.refuse_if(r.guard.add(r.bad_answer(True), far),
                    String("two points coincide or are antipodes, where the distance has no derivative"))
        var h = String("P=sin(0.5*(lat2-lat1));Q=sin(0.5*(lon2-lon1));")
        var form = String("P*P+cos(lat1)*cos(lat2)*Q*Q")
        var by = List[String]()
        for j in range(4):  # small-loop(the four angles)
            by.append(names[j].copy())
        var slopes = _formula(r.backward, h + form, names, values, by)
        # 1 - h from its own small terms (core/haversine_cell.mojo's antipodal form): near opposite points h rounds to 1
        var rest = String("S=sin(0.5*(lat1+lat2));C=cos(0.5*(lon2-lon1));J=S*S+cos(lat1)*cos(lat2)*C*C;")
        var root = _formula(r.backward, h + rest + "H=" + form + ";G/sqrt(H*J)", names, values, List[String]())[0]
        for j in range(4):  # small-loop(as above)
            _give_items(call, r, call.array_inputs[j], r.backward.scale(r.backward.mul(slopes[j], root), radius * scale))
        return True
    # the ellipsoid's semi-major axis, e^2 and 1 - e^2: WGS-84's, or of the two axes the frames' `ell` gives
    var major = String("6378137")
    var square = String("0.0066943799901413165")
    var rest = String("0.9933056200098587")
    var given = call.at("ell")
    if given >= 0:
        ref axes = call.values[given].numbers
        if len(axes) != 2:
            return False
        var flat = (axes[0] - axes[1]) / axes[0]
        var e2 = flat * (2.0 - flat)
        major = String("Ea")
        square = String("Eq")
        rest = String("Er")
        names.append(major.copy())
        values.append(r.backward.full([1], Float32(axes[0])))
        names.append(square.copy())
        values.append(r.backward.full([1], Float32(e2)))
        names.append(rest.copy())
        values.append(r.backward.full([1], Float32(1.0 - e2)))
    var ellipsoid = String("W=sqrt(1-") + square + "*s*s);N=" + major + "/W;M=N*" + rest + "/(W*W);"
    if name == "astro.vincenty_inverse":
        # the first variation of a geodesic's length: each end moves along or against the line
        r.refuse_answer(True, String("two points coincide, or the method did not converge, where the distance has no derivative"))
        for e in range(2):  # small-loop(the two ends)
            var here = names.copy()
            var words = values.copy()
            here.append(String("z"))
            words.append(r.backward.scale(azimuths[e], scale))
            var end = String("1") if e == 0 else String("2")
            var sign = String("-1") if e == 0 else String("1")
            var text = String("s=sin(lat") + end + ");" + ellipsoid + sign + "*G*M*cos(z)&" + sign + "*G*N*cos(lat" + end
            text += ")*sin(z)"
            var made = _formula(r.backward, text, here, words, List[String]())
            _give_items(call, r, call.array(String("lat") + end), r.backward.scale(made[0], scale))
            _give_items(call, r, call.array(String("lon") + end), r.backward.scale(made[1], scale))
        return True
    # the local frames' axes: e = (-sl, cl, 0), n = (-sp cl, -sp sl, cp), u = (cp cl, cp sl, sp)
    var from_local = name.startswith("astro.enu2") or name.startswith("astro.ned2")
    var to_local = name.endswith("2enu") or name.endswith("2ned")
    var weights: List[String] = [String("0"), String("0"), String("0")]  # of the ECEF words x, y, z in the answer
    if to_geodetic:
        r.refuse_answer(False, String("the point has no geodetic coordinates"))
        var angles: List[String] = [String("La"), String("Lo"), String("Lh")]
        for o in range(3):  # small-loop(the point's own coordinates)
            names.append(angles[o].copy())
            values.append(r.backward.scale(others[o], scale if o < 2 else Float32(1)))
        var latitude = r.guard.line(r.n if k == 0 else r.guard.output(r.n, 0, out_dims))
        latitude = r.guard.abs(r.guard.scale(latitude, scale))
        var pole = r.guard.compare(RULE_GE, latitude, r.guard.number(latitude, Float32(1.5707961)))
        r.refuse_if(r.guard.add(pole, r.bad_answer(False)),
                    String("the point is on the Earth's axis, where longitude and latitude have no derivative"))
        var out_scale = _RAD if degrees and k < 2 else Float32(1)
        var text = String("s=sin(La);c=cos(La);p=sin(Lo);q=cos(Lo);") + ellipsoid
        if k == 0:
            text += "F=G/(M+Lh);-F*s*q&-F*s*p&F*c"
        elif k == 1:
            text += "F=G/((N+Lh)*c);-F*p&F*q&0*F"
        else:
            text += "G*c*q&G*c*p&G*s"
        var step = _formula(r.backward, text, names, values, List[String]())
        var words: List[String] = [String("Gx"), String("Gy"), String("Gz")]
        for d in range(3):  # small-loop(the ECEF words)
            names.append(words[d].copy())
            values.append(r.backward.scale(step[d], out_scale))
            weights[d] = words[d].copy()
        if not from_local:
            var ecef: List[String] = [String("x"), String("y"), String("z")]
            for d in range(3):  # small-loop(as above)
                _give_items(call, r, call.array(ecef[d]), values[len(values) - 3 + d])
            return True
    elif from_local or name == "astro.geodetic2ecef":
        weights[k] = String("G")
    var ned = name.find("ned") >= 0
    var origin = String("")
    if from_local or to_local:
        origin = String("sp=sin(lat0);cp=cos(lat0);sl=sin(lon0);cl=cos(lon0);n0=") + major + "/sqrt(1-" + square + "*sp*sp);"
        origin += String("x0=(n0+h0)*cp*cl;y0=(n0+h0)*cp*sl;z0=(n0*") + rest + "+h0)*sp;"
    var text = String("")
    if from_local:
        # (enu2ecef names its offsets e1, n1, u1; every ned2 function n, e, d)
        var up = String("-1*d") if ned else (String("u1") if _entry(call, String("u1")) >= 0 else String("u"))
        var east = String("e1") if _entry(call, String("e1")) >= 0 else String("e")
        var north = String("n1") if _entry(call, String("n1")) >= 0 else String("n")
        text = origin + "U=" + up + ";T=cp*U-sp*" + north + ";"
        text += weights[0] + "*(x0+cl*T-sl*" + east + ")+" + weights[1] + "*(y0+sl*T+cl*" + east + ")+" + weights[2]
        text += "*(z0+sp*U+cp*" + north + ")"
    else:
        var point = String("X=x;Y=y;Z=z;")
        if name.startswith("astro.geodetic2"):
            var height = String("alt") if _entry(call, String("alt")) >= 0 else String("h")
            point = String("s=sin(lat);c=cos(lat);N=") + major + "/sqrt(1-" + square + "*s*s);X=(N+" + height
            point += ")*c*cos(lon);Y=(N+" + height + ")*c*sin(lon);Z=(N*" + rest + "+" + height + ")*s;"
        if not to_local:
            text = point + weights[0] + "*X+" + weights[1] + "*Y+" + weights[2] + "*Z"
        else:
            text = point + origin + "I=X-x0;J=Y-y0;K=Z-z0;T=cl*I+sl*J;"
            var which = k
            if ned:
                which = 1 - k if k < 2 else 2
            if which == 0:
                text += "G*(cl*J-sl*I)"
            elif which == 1:
                text += "G*(cp*K-sp*T)"
            else:
                text += String("-1" if ned else "1") + "*G*(sp*K+cp*T)"
    _give_formula(call, r, text, names, values, scale)
    return True
