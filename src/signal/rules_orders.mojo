# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SPECIAL FUNCTIONS WHOSE ANSWER HAS AN AXIS MORE THAN THEIR ARGUMENT (lane w1106, 2026-12-29; docs/plans/
SCIENTIFIC_COMPOSITION.md part (d) T4): complex answers of a real argument, pairs along a last axis, and answers with every order
or every derivative along a first one. The derivative in the argument is the function's own at the next order, its other
output, or the second derivative its differential equation gives; every other argument is a whole number or an order, without a
derivative in the library's functions.

  hankel1, hankel2      (H_(v-1) - H_(v+1)) / 2;  the scaled forms the same of the scaled values, -i E of the first kind, +i E of
                        the second
  h1vp, h2vp            the next derivative, n + 1
  kelvin                Be' = Bep, Ke' = Kep, and w'' = i w - w' / x of either
  lambertw              e^-W / (1 + W), from W e^W = z
  modfresnelp, -m       F' = -exp(+-i x^2);  K' = -+2 i x K - exp(-+i pi / 4) / sqrt(pi)
  wofz                  -2 z w + 2 i / sqrt(pi)
  legendre_p, assoc_legendre_p, sph_legendre_p and their _all forms   the same call with one derivative more, up to diff_n = 1
  lqn, lqmn             Q'' = (2 z Q' - (n (n + 1) - m^2 / (1 - z^2)) Q) / (1 - z^2)
  riccati_jn, riccati_yn   S'' = (k (k + 1) / x^2 - 1) S
  lmbda                 L'' = -L - (2 v + 1) L' / x
  pbdv_seq, pbvv_seq    D'' = (x^2 / 4 - v - 1/2) D;  pbdn_seq, of the orders 0, 1, .., the same of its complex values

REFUSED in words: a complex argument (a pair is not told from two real numbers here), an order or a degree, diff_n = 2, orders
below 1 of the parabolic cylinder functions.

CARE: once per node, output and set of shapes. State: none; no code but these statements."""
from autograd.function_rule_kit import RuleCall, rule_mark
from autograd.function_rule_state import RuleStatement, stated_number
from autograd.function_rule_steps import _counting
from autograd.function_rule_calls import _settings
from autograd.rule_text import rule_row

comptime ORDERS_FIRST = 20600

comptime ORDER_NAMES: StaticString = """
hankel1,hankel1e,hankel2,hankel2e,h1vp,h2vp,kelvin,lambertw,modfresnelp,modfresnelm,wofz
legendre_p,legendre_p_all,assoc_legendre_p,assoc_legendre_p_all,sph_legendre_p,sph_legendre_p_all
lqn,lqmn,riccati_jn,riccati_yn,lmbda,pbdv_seq,pbvv_seq,pbdn_seq
"""


def fn_orders_find(name: String) raises -> Int:
    """The rule of the function 'special.<name>', -1 for a function without one here."""
    if not name.startswith("special."):
        return -1
    var row = String("")
    return ORDERS_FIRST if rule_row(ORDER_NAMES, String(name[byte=8:]), row) >= 0 else -1


def fn_orders_words(name: String) raises -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if fn_orders_find(name) < 0:
        return String("")
    return String(". Its rule serves the real argument (not an order, a degree or a branch), and with diff_n at most 1: gradients with "
                  + "respect to whichever of z, x and theta it takes")


def fn_orders_outputs(call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]):
    """The output a second derivative or a first one is read from, of the answer's extents."""
    var other = -1
    if call.name == "special.kelvin":
        other = (call.output + 2) % 4
    elif (call.name == "special.lqn" or call.name == "special.lqmn" or call.name == "special.riccati_jn"
          or call.name == "special.riccati_yn" or call.name == "special.lmbda" or call.name == "special.pbdv_seq"
          or call.name == "special.pbvv_seq" or call.name == "special.pbdn_seq"):
        other = 1 - call.output
    if other >= 0:
        outputs.append(other)
        dims.append(call.out_shape.dims())


def _pair(mut s: RuleStatement, v: Int, which: Int) raises -> Int:
    """The real (0) or imaginary (1) parts of the pairs v, their axis kept with length 1."""
    return s.p.narrow(v, -1, which, 1)


def _turned(mut s: RuleStatement, v: Int, by: Float32) raises -> Int:
    """`by` times i times the pairs v."""
    var re = s.p.scale(_pair(s, v, 1), -by)
    var im = s.p.scale(_pair(s, v, 0), by)
    return s.p.join([re, im], -1)


def _numbers(mut s: RuleStatement, re: Float64, im: Float64) raises -> Int:
    return s.p.join([s.constant(re), s.constant(im)], 0)


def fn_orders_state(rule: Int, call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The function's answer as it moves with its real argument (module note); -1: no rule for these arguments."""
    var name = String(call.name[byte=8:])
    if s.arg(String("out")) >= 0 or s.arg(String("where")) >= 0:
        return -1
    var word = String("z")
    if name.startswith("sph_legendre"):
        word = String("theta")
    elif (name == "kelvin" or name.startswith("modfresnel") or name.startswith("riccati") or name == "lmbda"
          or name == "pbdv_seq" or name == "pbvv_seq"):
        word = String("x")
    var z = s.arg(word)
    if z < 0:
        return -1
    for k in range(len(s.given)):  # small-loop(the node's array arguments)
        if s.needs[k] and call.array_keys[k] != word:
            return -1
    var complex_answer = (name.startswith("hankel") or name == "h1vp" or name == "h2vp" or name == "kelvin" or name == "lambertw"
                          or name.startswith("modfresnel") or name == "wofz" or name == "pbdn_seq")
    if complex_answer != call.complex:
        return -1
    var slope: Int
    if complex_answer:
        # (each argument of the pairs' rank less one: a complex argument has the pairs' own)
        if s.p.rank(z) + 1 > call.out_shape.ndim:
            return -1
        slope = _complex_slope(call, s, name, z)
        if slope < 0:
            return -1
        var tall = s.p.dims(z)
        tall.append(1)
        return s.along(s.answer, s.p.reshape(z, tall), slope)
    if name.find("legendre") >= 0:
        slope = _next_derivative(call, s, word, z)
    else:
        slope = _by_equation(call, s, name, z)
    return -1 if slope < 0 else s.along(s.answer, z, slope)


def _complex_slope(call: RuleCall, mut s: RuleStatement, name: String, z: Int) raises -> Int:
    """The derivative as pairs of the answer's shape."""
    var dims = call.out_shape.dims()
    var tall = s.p.dims(z)
    tall.append(1)
    var x = s.p.reshape(z, tall)  # (beside the pairs' axis)
    if name.startswith("hankel") or name == "h1vp" or name == "h2vp":
        var v = s.number_or(call, String("v"), 0.0)
        var keys = rule_mark(String("v"), 0) + ", " + rule_mark(String("z"), 1)
        if name == "h1vp" or name == "h2vp":
            return s.p.call(call.name, [v, z], keys + ", \"n\": " + String(call.whole("n", 1) + 1), dims)
        var one = s.p.number(v, Float32(1))
        var below = s.p.call(call.name, [s.p.sub(v, one), z], keys, dims)
        var above = s.p.call(call.name, [s.p.add(v, one), z], keys, dims)
        var made = s.p.scale(s.p.sub(below, above), Float32(0.5))
        if name == "hankel1e":
            return s.p.add(made, _turned(s, s.answer, Float32(-1)))
        if name == "hankel2e":
            return s.p.add(made, _turned(s, s.answer, Float32(1)))
        return made
    if name == "pbdn_seq":
        if call.output == 0:
            return s.others[0]
        if call.output != 1 or call.out_shape.ndim != 2 or s.p.shapes[z].count() != 1:
            return -1
        var orders = s.p.reshape(_counting(s.p, call.out_shape.d[0]), [call.out_shape.d[0], 1])
        return s.formula(String("(0.25*z*z-n-0.5)*f"), [String("f"), String("z"), String("n")],
                         [s.others[0], s.p.reshape(z, [1, 1]), orders])
    if name == "kelvin":
        if call.output < 2:
            return s.others[0]
        return s.p.sub(_turned(s, s.others[0], Float32(1)), s.p.div(s.answer, x))
    if name == "lambertw":
        # e^-(a + i b) / (1 + a + i b) = e^-a (cos b - i sin b) (1 + a - i b) / ((1 + a)^2 + b^2)
        var names: List[String] = [String("a"), String("b")]
        var values: List[Int] = [_pair(s, s.answer, 0), _pair(s, s.answer, 1)]
        var re = s.formula(String("exp(-a)*((1+a)*cos(b)-b*sin(b))/((1+a)*(1+a)+b*b)"), names, values)
        var im = s.formula(String("-exp(-a)*((1+a)*sin(b)+b*cos(b))/((1+a)*(1+a)+b*b)"), names, values)
        return s.p.join([re, im], -1)
    if name == "wofz":
        var pulled = s.p.scale(s.p.mul(s.answer, x), Float32(-2))
        return s.p.add(pulled, _numbers(s, 0.0, 1.1283791670955126))
    # the modified Fresnel integrals, the lower signs those of modfresnelm
    var side = Float32(1) if name == "modfresnelp" else Float32(-1)
    if call.output == 0:
        var square = s.p.mul(x, x)
        return s.p.join([s.p.scale(s.cos(square), Float32(-1)), s.p.scale(s.sin(square), -side)], -1)
    var turned = _turned(s, s.p.mul(s.answer, x), Float32(-2) * side)
    return s.p.add(turned, _numbers(s, -0.3989422804014327, 0.3989422804014327 * Float64(side)))


def _next_derivative(call: RuleCall, mut s: RuleStatement, word: String, z: Int) raises -> Int:
    """Derivatives 1 .. diff_n + 1: the function with one derivative more, less its first row."""
    var most = call.whole("diff_n", 0)
    if most > 1:
        return -1
    var members = String("")
    for k in range(len(call.array_keys)):  # small-loop(the node's array arguments)
        members += (String(", ") if k > 0 else String("")) + rule_mark(call.array_keys[k], k)
    var without: List[String] = [String("diff_n")]
    members += _settings(call, without) + ", \"diff_n\": " + String(most + 1)
    var dims = call.out_shape.dims()
    dims[0] = most + 2
    var made = s.p.call(call.name, s.given, members, dims)
    return s.p.narrow(made, 0, 1, most + 1)


def _by_equation(call: RuleCall, mut s: RuleStatement, name: String, z: Int) raises -> Int:
    """The other output for the values; for the derivatives, the function's differential equation."""
    if call.output == 0:
        return s.others[0]
    if call.output != 1:
        return -1
    var value = s.others[0]
    var rank = call.out_shape.ndim
    var count = call.out_shape.d[1 if name == "lqmn" else 0]
    var wide = List[Int](length=rank, fill=1)
    wide[1 if name == "lqmn" else 0] = count
    var orders = s.p.reshape(_counting(s.p, count), wide)
    var names: List[String] = [String("f"), String("g"), String("z"), String("n"), String("m")]
    var values: List[Int] = [value, s.answer, z, orders, s.constant(0.0)]
    if name == "lqn" or name == "lqmn":
        if name == "lqmn":
            var tall = List[Int](length=rank, fill=1)
            tall[0] = call.out_shape.d[0]
            values[4] = s.p.reshape(_counting(s.p, tall[0]), tall)
        return s.formula(String("P=(1-z)*(1+z);(2*z*g-(n*(n+1)-m*m/P)*f)/P"), names, values)
    if name.startswith("riccati"):
        return s.formula(String("(n*(n+1)/(z*z)-1)*f"), names, values)
    # orders v - int(v), .., v
    var v = 0.0
    if not stated_number(call, String("v"), v) or v < (0.0 if name == "lmbda" else 1.0) or count != Int(v) + 1:
        return -1
    values[4] = s.constant(v - Float64(Int(v)))
    if name == "lmbda":
        return s.formula(String("-f-(2*(n+m)+1)*g/z"), names, values)
    return s.formula(String("(0.25*z*z-n-m-0.5)*f"), names, values)
