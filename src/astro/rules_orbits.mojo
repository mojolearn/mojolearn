# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ORBITS AND THE DIRECT GEODESIC AS THEIR OWN FORMULAS (lane w1106g, 2026-12-30; docs/plans/SCIENTIFIC_COMPOSITION.md part (d), T4;
beside the functions since lane w1110e, answered by astro/rule_rows_astro.mojo), over autograd/function_rule_state.mojo.

  astro.vincenty_direct              Vincenty's series; its fixed point written four times over
  astro.state_to_kepler              the elements; an angle moves by (x dy - y dx) / (x^2 + y^2)
  astro.kepler_propagate             Lagrange's f and g, the change of eccentric anomaly by Kepler's equation differentiated
  astro.propagate_orbits, ballistic_trajectory   without drag or J2 the same; else the motion written by 48 or fewer Runge-Kutta steps,
                                     whatever integrator the call names: the derivative of the motion, not of the integrator's steps

THE FORCE'S CONSTANTS (lane w1227, 2026-12-31): mu, j2, r_eq, the drag's numbers and g are array arguments of the functions, one
number or one a body, so each has its gradient as the state has. No equation is added for them. Two bodies: the motion in units
where a body's distance l and the constant are 1 is the same for every mu, x(t; r, v, mu) = l X(r / l, v / s, t s / l) with
s = sqrt(mu / l), so the unit of speed moves with mu and everything after it is the chain rule. Of the elements, the inclination and
the node are the orbit's plane, r x v, whatever mu is: 0, and not the rounding of two halves that cancel. The other motions: the
constants enter each stage of the steps written here, whose derivative is the sensitivity equations' by the same steps (dS/dt = J S +
df/dmu, S the state's derivative). A constant the force model does not read has the gradient 0.

REFUSED in words: circular and equatorial orbits for the elements they do not have; more than 48 output times of a motion with drag; a
motion written again that is not the function's own.

CARE: once per node, output and set of shapes; the loops are over a call's axes and times. State: none. Unsafe memory operations:
none."""
from autograd.function_rule_kit import RuleCall, RULE_LE
from autograd.function_rule_parts import EMBEDDINGS_FIRST
from autograd.function_rule_state import RuleStatement, stated_checked, stated_number
from autograd.function_rule_steps import _spread
from autograd.function_rule_support import _moving
from autograd.function_rules_expr import rule_row
from autograd.rule_text import rule_cut

comptime ORBITS_RULE = EMBEDDINGS_FIRST + 1

comptime ORBIT_NAMES: StaticString = """
astro.vincenty_direct,astro.state_to_kepler,astro.kepler_propagate,astro.propagate_orbits,astro.ballistic_trajectory
"""

comptime _MOST_STEPS = 48
comptime _RADIAN = 57.29577951308232
comptime _EARTH = 398600441800000.0

#: the constants of the functions' forces, every name one of them takes
comptime _CONSTANTS: StaticString = "mu,j2,r_eq,ballistic_coefficient,rho0,h0,scale_height,omega,g"


def orbits_find(name: String) raises -> Int:
    """The rule of function `name`, -1 for a function without one here."""
    var row = String("")
    return ORBITS_RULE if rule_row(ORBIT_NAMES, name, row) >= 0 else -1


def orbits_words(name: String) raises -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if orbits_find(name) < 0:
        return String("")
    if name == "astro.vincenty_direct":
        return String(". Its rule serves the point, the azimuth and the distance; the tolerance is a number")
    return String(". Its rule serves the state, the times and the force's constants; the steps, the tolerances and t0 are numbers")


def orbits_outputs(call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]) raises:
    """The other output of a motion of two bodies, which its statement reads, and its extents."""
    if _closed(call) and call.output < 2:
        outputs = [1 - call.output]
        dims = [call.out_shape.dims()]


def orbits_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The function's formula for the output asked for, -1 where these arguments have none here."""
    if call.complex:
        return -1
    if call.name == "astro.vincenty_direct":
        return _geodesic(call, s)
    var made: Int
    if call.name == "astro.state_to_kepler":
        made = _elements_of(call, s)
    else:
        made = _two_bodies(call, s) if _closed(call) else _motion(call, s)
    if made < 0:
        return made
    # a constant the answer does not move with (J2 under two bodies, the drag's numbers without drag) has the gradient 0
    var names = rule_cut(String(_CONSTANTS), ord(","))
    for k in range(len(names)):  # small-loop(the constants)
        if s.wants(names[k]):
            var none = s.p.scale(s.total(s.arg(names[k])), Float32(0))
            made = s.p.add(made, s.p.reshape(none, List[Int](length=s.p.rank(made), fill=1)))
    return made


def _constant(call: RuleCall, mut s: RuleStatement, name: String, default: Float64) raises -> Int:
    """Constant `name` of the force, (bodies, 1) or one number, (1, 1)."""
    var v = s.number_or(call, name, default)
    return s.p.reshape(v, [s.p.shapes[v].count(), 1])


# ================================================================================================ angles
def _turn(mut s: RuleStatement, y: Int, x: Int) raises -> Int:
    """0, with the derivative of the angle whose sine and cosine go as y and x, in radians."""
    var square = s.hold(s.p.add(s.p.mul(y, y), s.p.mul(x, x)))
    s.refuse(s.formula(String("lt(q,0.00000001)"), [String("q")], [square]), String("an angle that is not defined there"))
    var names: List[String] = [String("a"), String("b"), String("c"), String("d"), String("q")]
    var up = _moving(s, y)
    var right = _moving(s, x)
    var held_x = s.hold(x)
    var held_y = s.hold(y)
    return s.formula(String("(b*a-c*d)/q"), names, [up, held_x, held_y, right, square])


def _angle(mut s: RuleStatement, known: Int, y: Int, x: Int, unit: Float64) raises -> Int:
    """The angle answered, `unit` to a radian, moving with y and x; refused where it is not theirs."""
    var turned = s.p.scale(_turn(s, y, x), Float32(unit))
    var names: List[String] = [String("k"), String("u"), String("y"), String("x")]
    var off = s.formula(String("gt((cos(k/u)*x+sin(k/u)*y),0.9999*sqrt(x*x+y*y))"), names, [known, s.constant(unit), s.hold(y), s.hold(x)])
    s.refuse(s.p.sub(s.p.number(off, Float32(1)), off), String("the angle written again is not the function's own"))
    return s.p.add(known, turned)


# ================================================================================================ the geodesic
def _geodesic(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """Vincenty's direct series on WGS-84, U the reduced latitude, a the azimuth, g the angle on the auxiliary sphere."""
    if call.output > 2:
        return -1
    var unit = _RADIAN if call.truth("deg", True) else 1.0
    var rows = List[Int]()
    var named: List[String] = [String("lat1"), String("lon1"), String("azimuth1"), String("distance")]
    for k in range(4):  # small-loop(the four arguments)
        var v = s.arg(named[k])
        if v < 0:
            return -1
        rows.append(s.p.line(v))
    var turn = s.constant(1.0 / unit)
    var both: List[String] = [String("v"), String("u")]
    var up = s.formula(String("0.9966471893352525*sin(v*u)"), both, [rows[0], turn])
    var along_ = s.formula(String("cos(v*u)"), both, [rows[0], turn])
    var size = s.formula(String("sqrt(a*a+b*b)"), [String("a"), String("b")], [up, along_])
    var su = s.p.div(up, size)
    var cu = s.p.div(along_, size)
    var sa = s.formula(String("sin(v*u)"), both, [rows[2], turn])
    var ca = s.formula(String("cos(v*u)"), both, [rows[2], turn])
    var e = s.p.mul(cu, sa)  # the sine of the geodesic's azimuth at the equator
    var f = s.formula(String("1-e*e"), [String("e")], [e])
    # twice the angle from the equator to the start: its cosine and sine
    var pair: List[String] = [String("s"), String("c")]
    var ends: List[Int] = [su, s.p.mul(cu, ca)]
    var c2 = s.formula(String("Q=s*s+c*c; where(gt(Q,0),(c*c-s*s)/where(gt(Q,0),Q,1),1)"), pair, ends)
    var s2 = s.formula(String("Q=s*s+c*c; where(gt(Q,0),2*s*c/where(gt(Q,0),Q,1),0)"), pair, ends)
    var wave = s.p.scale(f, Float32(0.006739496742276434))
    var big = s.formula(String("1+w/16384*(4096+w*(-768+w*(320-175*w)))"), [String("w")], [wave])
    var small = s.formula(String("w/1024*(256+w*(-128+w*(74-47*w)))"), [String("w")], [wave])
    var first = s.formula(String("d/6356752.314245179/a"), [String("d"), String("a")], [rows[3], big])
    var angle = first
    var names: List[String] = [String("g"), String("b"), String("c"), String("s"), String("o")]
    for _ in range(4):  # small-loop(the fixed point: each turn takes the error times less than 0.004)
        var text = String("S=sin(g); C=cos(g); M=c*C-s*S; ")
        text += "o+b*S*(M+b/4*(C*(2*M*M-1)-b/6*M*(4*S*S-3)*(4*M*M-3)))"
        angle = s.formula(text, names, [angle, small, c2, s2, first])
    var sg = s.sin(angle)
    var cg = s.cos(angle)
    var five: List[String] = [String("s"), String("c"), String("a"), String("p"), String("q")]
    var numbers: List[Int] = [su, cu, ca, sg, cg]
    var back = s.formula(String("s*p-c*q*a"), five, numbers)
    if call.output == 0:
        var north = s.formula(String("s*q+c*p*a"), five, numbers)
        var flat = s.formula(String("0.9966471893352525*sqrt(e*e+t*t)"), [String("e"), String("t")], [e, back])
        return s.p.reshape(_angle(s, s.p.line(s.answer), north, flat, unit), call.out_shape.dims())
    if call.output == 2:
        return s.p.reshape(_angle(s, s.p.line(s.answer), e, s.p.scale(back, Float32(-1)), unit), call.out_shape.dims())
    var east = _turn(s, s.p.mul(sg, sa), s.formula(String("c*q-s*p*a"), five, numbers))
    var text = String("K=0.0033528106647474805; C=K/16*f*(4+K*(4-3*f)); M=c*cos(g)-s*sin(g); ")
    text += "(1-C)*K*e*(g+C*sin(g)*(M+C*cos(g)*(2*M*M-1)))"
    var less = s.formula(text, [String("f"), String("e"), String("g"), String("c"), String("s")], [f, e, angle, c2, s2])
    var moved = s.p.scale(s.p.sub(east, _moving(s, less)), Float32(unit))
    return s.p.reshape(s.p.add(s.p.add(s.p.line(s.answer), _moving(s, rows[1])), moved), call.out_shape.dims())


# ================================================================================================ two bodies
def _state_of(mut s: RuleStatement, r: Int, v: Int, mu: Int, mut lengths: Int, mut speeds: Int) raises -> List[Int]:
    """The six numbers of each body, (bodies, 1) each, or (1, 1) of what all of them share, in units where the body's distance and
    the constant `mu` (`_constant`) are 1: the unit of speed moves with mu, and with nothing else."""
    var place = s.p.reshape(r, [s.p.shapes[r].count() // 3, 3])
    var speed = s.p.reshape(v, [s.p.shapes[v].count() // 3, 3])
    lengths = s.hold(s.p.sqrt(s.p.sum(s.p.mul(place, place), [1])))
    speeds = s.formula(String("sqrt(m/l)"), [String("m"), String("l")], [mu, lengths])
    var near = s.p.div(place, lengths)
    var slow = s.p.div(speed, speeds)
    var parts = List[Int]()
    for k in range(3):  # small-loop(x, y, z)
        parts.append(s.p.narrow(near, 1, k, 1))
    for k in range(3):  # small-loop(as above)
        parts.append(s.p.narrow(slow, 1, k, 1))
    return parts^


def _six() -> List[String]:
    return [String("x"), String("y"), String("z"), String("a"), String("b"), String("c")]


def _elements_of(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """h = r x v, e = (v^2 - 1 / r) r - (r.v) v, the node (-h_y, h_x): inc from |h_xy| and h_z, raan from h_x and -h_y, argp from
    e_z |h| and e.node, nu from (r.v) |h| and h^2 - r."""
    var r = s.arg(String("r"))
    var v = s.arg(String("v"))
    if r < 0 or v < 0 or call.output > 5:
        return -1
    var lengths = -1
    var speeds = -1
    var mu = _constant(call, s, String("mu"), _EARTH)
    if call.output == 2 or call.output == 3:  # (the orbit's plane: module note)
        mu = s.hold(mu)
    var parts = _state_of(s, r, v, mu, lengths, speeds)
    var unit = _RADIAN if call.truth("deg", False) else 1.0
    var known = s.p.reshape(s.answer, [call.out_shape.count(), 1])
    var names = _six()
    var common = String("R=sqrt(x*x+y*y+z*z); W=a*a+b*b+c*c; D=x*a+y*b+z*c; H=y*c-z*b; I=z*a-x*c; J=x*b-y*a; T=W-1/R; ")
    var made: Int
    if call.output == 0:
        made = s.p.mul(s.formula(common + "1/(2/R-W)", names, parts), lengths)
        stated_checked(s, s.p.div(made, lengths), s.p.div(known, lengths), "0.0001")
    elif call.output == 1:
        var square = s.formula(common + "(T*x-D*a)*(T*x-D*a)+(T*y-D*b)*(T*y-D*b)+(T*z-D*c)*(T*z-D*c)", names, parts)
        s.refuse(s.formula(String("lt(q,0.00000001)"), [String("q")], [square]), String("a circular orbit's eccentricity has no derivative"))
        made = s.p.sqrt(square)
        stated_checked(s, made, known, "0.0001")
    elif call.output == 2:
        var flat = s.formula(common + "H*H+I*I", names, parts)
        s.refuse(s.formula(String("lt(q,0.00000001)"), [String("q")], [flat]), String("an equatorial orbit's inclination has no derivative"))
        made = _angle(s, known, s.p.sqrt(flat), s.formula(common + "J", names, parts), unit)
    elif call.output == 3:
        made = _angle(s, known, s.formula(common + "H", names, parts), s.formula(common + "0-I", names, parts), unit)
    elif call.output == 4:
        var flat = s.formula(common + "H*H+I*I", names, parts)
        s.refuse(s.formula(String("lt(q,0.00000001)"), [String("q")], [flat]), String("an equatorial orbit has no node"))
        made = _angle(s, known, s.formula(common + "(T*z-D*c)*sqrt(H*H+I*I+J*J)", names, parts),
                      s.formula(common + "H*(T*y-D*b)-I*(T*x-D*a)", names, parts), unit)
    else:
        made = _angle(s, known, s.formula(common + "D*sqrt(H*H+I*I+J*J)", names, parts),
                      s.formula(common + "H*H+I*I+J*J-R", names, parts), unit)
    return s.p.reshape(made, call.out_shape.dims())


def _closed(call: RuleCall) raises -> Bool:
    """The motion is that of two bodies: Kepler's."""
    if call.name == "astro.kepler_propagate":
        return True
    return call.name == "astro.propagate_orbits" and call.text("force_model", String("two_body")) == "two_body"


def _two_bodies(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """r(t) = f r0 + g v0 and v(t) = f' r0 + g' v0; E the change of eccentric anomaly, whose cosine and sine the answer itself gives (f
    and f' are areas over h), and which moves by Kepler's equation E - (1 - 1/a) sin E + d (1 - cos E) / sqrt(a) = t / a^(3/2), d = r0.v0."""
    var r = s.arg(String("r0"))
    var v = s.arg(String("v0"))
    var time = s.arg(String("t") if call.name.endswith("kepler_propagate") else String("t_eval"))
    if r < 0 or v < 0 or time < 0 or call.output > 1 or len(s.others) != 1:
        return -1
    var times = s.p.shapes[time].count()
    var lengths = -1
    var speeds = -1
    var parts = _state_of(s, r, v, _constant(call, s, String("mu"), _EARTH), lengths, speeds)
    var bodies = call.out_shape.count() // (3 * times)  # (what has one item for all of them is broadcast)
    var since = s.p.reshape(time, [1, times])
    if not call.name.endswith("kepler_propagate"):
        since = s.p.sub(since, s.p.reshape(s.number_or(call, String("t0"), 0.0), [1, 1]))
    var passed = s.p.div(s.p.mul(since, speeds), lengths)  # (bodies, T)
    var place = s.p.reshape(s.answer if call.output == 0 else s.others[0], [bodies, times, 3])
    var speed = s.p.reshape(s.others[0] if call.output == 0 else s.answer, [bodies, times, 3])
    var names = _six()
    names.append(String("p"))
    names.append(String("q"))
    names.append(String("w"))
    var start = parts.copy()
    var here = List[Int]()
    var there = List[Int]()
    for k in range(3):  # small-loop(x, y, z)
        here.append(s.p.div(s.p.reshape(s.p.narrow(place, 2, k, 1), [bodies, times]), lengths))
        there.append(s.p.div(s.p.reshape(s.p.narrow(speed, 2, k, 1), [bodies, times]), speeds))
    var known = List[Int]()
    for k in range(6):  # small-loop(the state)
        known.append(s.hold(start[k]))
    var area = String("H=y*c-z*b; I=z*a-x*c; J=x*b-y*a; Q=H*H+I*I+J*J; ")
    var f = s.formula(area + "((q*c-w*b)*H+(w*a-p*c)*I+(p*b-q*a)*J)/Q", names,
                      [known[0], known[1], known[2], known[3], known[4], known[5], here[0], here[1], here[2]])
    var slope = s.formula(area + "((q*c-w*b)*H+(w*a-p*c)*I+(p*b-q*a)*J)/Q", names,
                          [known[0], known[1], known[2], known[3], known[4], known[5], there[0], there[1], there[2]])
    var far = s.formula(String("sqrt(p*p+q*q+w*w)"), [String("p"), String("q"), String("w")], here)
    var first = s.formula(String("sqrt(x*x+y*y+z*z)"), [String("x"), String("y"), String("z")], [start[0], start[1], start[2]])
    var axis = s.formula(String("1/(2/r-a*a-b*b-c*c)"), [String("r"), String("a"), String("b"), String("c")],
                         [first, start[3], start[4], start[5]])
    var d = s.formula(String("x*a+y*b+z*c"), _six(), start)
    s.refuse(s.p.compare(RULE_LE, axis, s.p.number(axis, Float32(0))), String("the orbit is not an ellipse"))
    # the change of eccentric anomaly, held: its cosine c, its sine s and, by Kepler's equation, itself
    var small: List[String] = [String("f"), String("r"), String("a"), String("l")]
    var c = s.hold(s.formula(String("1-(1-f)*r/a"), small, [f, first, axis, far]))
    var sine = s.hold(s.formula(String("0-f*r*l/sqrt(a)"), small, [slope, first, axis, far]))
    s.refuse(s.formula(String("gt(abs(c*c+s*s-1),0.02)"), [String("c"), String("s")], [c, sine]),
             String("the motion written again is not the function's own"))
    var all: List[String] = [String("c"), String("s"), String("r"), String("a"), String("d"), String("t")]
    var numbers: List[Int] = [c, sine, first, axis, d, passed]
    var turned = s.formula(String("t/(a*sqrt(a))+(1-r/a)*s-d/sqrt(a)*(1-c)"), all, numbers)
    var rate = s.hold(s.formula(String("1-(1-r/a)*c+d/sqrt(a)*s"), all, numbers))
    var step = s.p.div(_moving(s, turned), rate)  # dE
    all.append(String("e"))
    all.append(String("k"))
    numbers.append(step)
    numbers.append(s.hold(turned))
    var circle = String("C=c-s*e; S=s+c*e; ")
    var ends = List[Int]()
    if call.output == 0:
        ends = [s.formula(circle + "1-a/r*(1-C)", all, numbers), s.formula(circle + "t-a*sqrt(a)*(k+e-S)", all, numbers)]
    else:
        var length = String("L=a+(r-a)*C+d*sqrt(a)*S; ")
        ends = [s.formula(circle + length + "0-sqrt(a)/(r*L)*S", all, numbers), s.formula(circle + length + "1-a/L*(1-C)", all, numbers)]
    var made = List[Int]()
    for k in range(3):  # small-loop(x, y, z)
        var one = s.p.add(s.p.mul(ends[0], start[k]), s.p.mul(ends[1], start[k + 3]))
        made.append(s.p.reshape(s.p.mul(one, lengths if call.output == 0 else speeds), [bodies, times, 1]))
    var moved = _moving(s, s.p.join(made, 2))
    return s.p.add(s.answer, s.p.reshape(moved, call.out_shape.dims()))


# ================================================================================================ the other motions
def _motion(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The state by classical Runge-Kutta steps, as many between two output times as 48 allow, checked against the answer to 1 percent
    of the state's length."""
    var r = s.arg(String("r0"))
    var v = s.arg(String("v0"))
    var time = s.arg(String("t_eval"))
    if r < 0 or v < 0 or time < 0 or call.output > 1:
        return -1
    var times = s.p.shapes[time].count()
    var bodies = call.out_shape.count() // (3 * times)
    if times > _MOST_STEPS:
        return -1
    var steps = _MOST_STEPS // times
    var names = _six()
    var numbers = List[Int]()
    var texts = _force(call, s, names, numbers)
    var place = _spread(s.p, s.p.reshape(r, [s.p.shapes[r].count() // 3, 3]), [bodies, 3])
    var speed = _spread(s.p, s.p.reshape(v, [s.p.shapes[v].count() // 3, 3]), [bodies, 3])
    var state = List[Int]()
    for k in range(6):  # small-loop(the state)
        state.append(s.p.narrow(place if k < 3 else speed, 1, k % 3, 1))
    var line = s.p.line(time)
    var before = s.p.reshape(s.number_or(call, String("t0"), 0.0), [1, 1])
    var made = List[Int]()
    for t in range(times):  # driver-loop: over the output times, each from the state of the one before
        var now = s.p.reshape(s.p.narrow(line, 0, t, 1), [1, 1])
        var h = s.p.scale(s.p.sub(now, before), Float32(1.0 / Float64(steps)))
        before = now
        for _ in range(steps):  # driver-loop: over the steps of one interval
            var total = List[Int]()
            var slope = List[Int]()
            for stage in range(4):  # small-loop(the four stages)
                var at = state.copy()
                if stage > 0:
                    var part = s.p.scale(h, Float32(1.0 if stage == 3 else 0.5))
                    for k in range(6):  # small-loop(the state)
                        at[k] = s.p.add(state[k], s.p.mul(part, slope[k]))
                slope = [at[3], at[4], at[5]]
                var args = at.copy()
                for k in range(len(numbers)):  # small-loop(the force's constants)
                    args.append(numbers[k])
                for k in range(3):  # small-loop(x, y, z)
                    slope.append(s.formula(texts[k], names, args))
                for k in range(6):  # small-loop(the state)
                    var weighed = s.p.scale(slope[k], Float32(1.0 if stage == 0 or stage == 3 else 2.0))
                    if stage == 0:
                        total.append(weighed)
                    else:
                        total[k] = s.p.add(total[k], weighed)
            for k in range(6):  # small-loop(the state)
                state[k] = s.p.add(state[k], s.p.scale(s.p.mul(h, total[k]), Float32(1.0 / 6.0)))
        var first = 0 if call.output == 0 else 3
        made.append(s.p.reshape(s.p.join([state[first], state[first + 1], state[first + 2]], 1), [bodies, 1, 3]))
    var all = s.p.join(made, 1)
    var known = s.p.reshape(s.answer, [bodies, times, 3])
    var size = s.p.sqrt(s.p.sum(s.p.mul(known, known), [2]))
    s.refuse(s.formula(String("gt(abs(a-b),0.01*n+0.001)"), [String("a"), String("b"), String("n")], [s.hold(all), known, size]),
             String("the motion in 48 steps is not the function's own: fewer or nearer output times"))
    return s.p.reshape(s.p.add(known, _moving(s, all)), call.out_shape.dims())


def _force(call: RuleCall, mut s: RuleStatement, mut names: List[String], mut numbers: List[Int]) raises -> List[String]:
    """The acceleration along x, y and z as expressions of the state x, y, z, a, b, c and the constants appended here."""
    var falls = call.name == "astro.ballistic_trajectory"
    var model = String("drag") if falls else call.text("force_model", String("two_body"))
    var one = 0.0  # (a number of the call reaches a statement as a tensor: a coefficient written as 0 is no drag all the same)
    var told = stated_number(call, String("ballistic_coefficient"), one)
    var drags = (falls or model.endswith("drag")) and (one != 0.0 if told else s.arg(String("ballistic_coefficient")) >= 0)
    names.append(String("m"))
    numbers.append(_constant(call, s, String("g"), 9.80665) if falls else _constant(call, s, String("mu"), _EARTH))
    var common = String("")
    var parts: List[String] = [String("x-x"), String("y-y"), String("z-z-m")]
    if not falls:
        names.append(String("q"))
        numbers.append(_constant(call, s, String("r_eq"), 6378137.0))
        common = String("S=x*x+y*y+z*z; R=sqrt(S); K=m/(S*R); ")
        parts = [String("0-K*x"), String("0-K*y"), String("0-K*z")]
        if model.startswith("j2"):
            names.append(String("j"))
            numbers.append(_constant(call, s, String("j2"), 0.00108262668))
            common += "C=1.5*j*K*(q/R)*(q/R); F=5*z*z/S; "
            parts[0] += "+C*x*(F-1)"
            parts[1] += "+C*y*(F-1)"
            parts[2] += "+C*z*(F-3)"
    if drags:
        var added: List[String] = [String("k"), String("h"), String("l"), String("o")]
        var density = _constant(call, s, String("rho0"), 1.225)
        var coefficient = _constant(call, s, String("ballistic_coefficient"), 0.0)
        var weight = s.p.mul(density, coefficient)
        var values: List[Int] = [s.p.scale(weight, Float32(0.5))]
        values.append(_constant(call, s, String("h0"), 0.0))
        values.append(_constant(call, s, String("scale_height"), 8500.0))
        values.append(s.constant(0.0) if falls else _constant(call, s, String("omega"), 7.292115e-05))
        for k in range(4):  # small-loop(the air's constants)
            names.append(added[k].copy())
            numbers.append(values[k])
        common += "U=a+o*y; V=b-o*x; N=U*U+V*V+c*c; "
        common += "D=k*exp(0-(" + (String("z") if falls else String("R-q")) + "-h)/l)*where(gt(N,0),sqrt(where(gt(N,0),N,1)),0); "
        parts[0] += "-D*U"
        parts[1] += "-D*V"
        parts[2] += "-D*c"
    var texts = List[String]()
    for k in range(3):  # small-loop(x, y, z)
        texts.append(common + parts[k])
    return texts^
