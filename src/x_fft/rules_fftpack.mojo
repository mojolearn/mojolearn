# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DERIVATIVE RULES OF scipy.fftpack's FUNCTIONS (lane w1288; the operators in their numbers: lane w1305), answered by
signal/rule_rows_signal.mojo. Every one is linear in x, so its gradient there is the transposed map of the answer's.

  fft, ifft, fft2, ifft2, fftn, ifftn, dct, idct, dst, idst, dctn, idctn, dstn, idstn, fftshift, ifftshift   (22520)
        scipy.fft's functions under older names: the rule is signal/rules_linear.mojo's, asked of the call as that module writes it:
        `shape` is s, and an inverse cosine or sine transform without a norm is the one of norm='forward', unscaled.
  rfft, irfft   (22521)   with P the real transform in FFTPACK's order, G the gradient, w = 1 at the frequencies 0 and n / 2 and
        1/2 at the others:
          P^T G   = sum over m of G_re cos(2 pi j m / n) - G_im sin(..) = n irfft(w G), for irfft counts a frequency between twice;
          rfft's transpose undone the same way, irfft^T G = (1 / n) (1 / w) rfft(G).
        What the forward cropped or padded is padded or cropped back.
  the operators   (22522)   A = F^-1 diag(k_m) F turns real sequences into real ones, so A^T = F^-1 diag(conj k_m) F: where k_m is
        real A itself (ss_diff, cc_diff, diff of an even order), where it is imaginary -A (tilbert, itilbert, hilbert, ihilbert,
        cs_diff, sc_diff, diff of an odd order), and shift(x, a) goes back by -a.
        IN THEIR NUMBERS, each a tensor of one value: the gradient in a number c is <G, A_c x>, A_c the operator of the factors dk_m / dc.
        With D = diff and t = 2 pi m / period, p = t a, q = t b, each A_c is a product of the operators themselves, in their float64
        factors, but for one frequency:
          tilbert   i coth(t h):           D C C, C = cs_diff(., 0, h), for C C has the factors -1 / sinh^2
          itilbert  -i tanh(t h):          -D C C, C = cc_diff(., 0, h), 1 / cosh^2
          cs_diff   -i cosh p / sinh q:    a: -D ss_diff;   b:  D tilbert(b) cs_diff
          sc_diff   i sinh p / cosh q:     a:  D cc_diff;   b: -D itilbert(b) sc_diff
          ss_diff   sinh p / sinh q:       a:  D cs_diff;   b:  D tilbert(b) ss_diff
          cc_diff   cosh p / cosh q:       a: -D sc_diff;   b: -D itilbert(b) cc_diff
          shift     exp(i t a):            a:  D shift
        D has the factor 0 at n / 2 of an even n, where the last three's factor is a real number that moves: its share, the sums of G and
        of x with alternating signs multiplied, over n, times the derivative of that number, is added; and ss_diff's a / b at m = 0.
        Every factor is a function of a / period and b / period, so the gradient in the period is -(a L_a + b L_b) / period; diff's
        factors are (1 / period)^order, so it is -order <G, y> / period, y the answer.
  convolve.convolve   (22523)   y = Q (omega (P x)), Q = n irfft = P^T (1 / w): with weights place by place its map is its own
        transpose, so the gradient in x is convolve(G, omega); in omega it is (1 / w) (P G) (P x), summed over the lines. With
        swap_real_imag the weights are followed by the exchange E of the two parts of each frequency, its own transpose, which
        leaves 1 / w as it is: the same two formulas with H, P H = E P G, for G: H = convolve(G, 1 / n everywhere, swap_real_imag).
        convolve_z is the sum of one of each.

rfftfreq and fftfreq have a rule in d (x_fft/rules_grids.mojo).

CARE: once per node and set of shapes. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleBuild, RuleCall, RuleProgram, rule_mark, rule_number_text
from autograd.function_rule_steps import _counting, _formula
from autograd.rule_door import RULE_T_VALUES
from core.member_schema_types import SCHEMA_VALUE_NONE, SCHEMA_VALUE_TEXT, SchemaValue
from core.native_json_value import json_float_text
from signal.rules_linear import fn_linear_find, fn_linear_rule

comptime FN_RULE_PACK_FIRST = 22520
comptime FN_RULE_PACK_LAST = 22523
comptime _SAME = 22520
comptime _ORDERED = 22521
comptime _OPERATOR = 22522
comptime _WEIGHTED = 22523


def _fft_name(name: String) -> String:
    """The name in scipy.fft of a function of scipy.fftpack."""
    return "fft." + String(name[byte=8:name.byte_length()])


def fn_pack_find(name: String) -> Int:
    """The rule of the function `name`, -1 for one without a rule here. Once per function node per session."""
    if not name.startswith("fftpack."):
        return -1
    if name == "fftpack.rfft" or name == "fftpack.irfft":
        return _ORDERED
    if name == "fftpack.convolve.convolve" or name == "fftpack.convolve.convolve_z":
        return _WEIGHTED
    if (name == "fftpack.diff" or name == "fftpack.tilbert" or name == "fftpack.itilbert" or name == "fftpack.hilbert"
            or name == "fftpack.ihilbert" or name == "fftpack.cs_diff" or name == "fftpack.sc_diff" or name == "fftpack.ss_diff"
            or name == "fftpack.cc_diff" or name == "fftpack.shift"):
        return _OPERATOR
    return _SAME if fn_linear_find(_fft_name(name)) >= 0 else -1


def fn_pack_holds(rule: Int) -> Bool:
    return rule >= FN_RULE_PACK_FIRST and rule <= FN_RULE_PACK_LAST


def fn_pack_words(name: String) -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if name == "fftpack.diff":
        return String(". Its rule serves x and period: order is a whole number")
    if fn_pack_find(name) == _OPERATOR and name != "fftpack.hilbert" and name != "fftpack.ihilbert":
        return String(". Its rule gives gradients with respect to whichever of x, h, a, b and period it takes, each number a tensor of one value")
    if fn_pack_find(name) == _WEIGHTED or fn_pack_find(name) < 0:
        return String("")
    return String(". Its rule gives gradients with respect to x")


def fn_pack_traits(rule: Int) -> Int:
    """Whether a tensor given for a number of the function is an argument of the rule's own (autograd/rule_door.mojo RULE_T_VALUES)."""
    return RULE_T_VALUES if rule == _OPERATOR else 0


def fn_pack_rule(rule: Int, call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """The programs of `rule` for this node into `r`; False: no rule for these arguments (module note)."""
    if rule == _WEIGHTED:
        return _weighted(call, r)
    if rule == _OPERATOR:
        return _operator(call, r)
    # (one input, x: a setting given as a tensor has no rule, and is refused by its name)
    if call.output != 0 or len(call.array_keys) != 1 or len(call.in_shapes) != 1 or call.in_ids[0]:
        return False
    if rule == _SAME:
        var own = _as_fft(call)
        return fn_linear_rule(fn_linear_find(own.name), own, r)
    return _ordered(call, r)


def _as_fft(call: RuleCall) -> RuleCall:
    """The call as scipy.fft's function is called (module note)."""
    var name = _fft_name(call.name)
    var keys = List[String]()
    var values = List[SchemaValue]()
    for k in range(len(call.keys)):  # small-loop(the node's named values)
        if call.keys[k] == "norm" and call.values[k].kind == SCHEMA_VALUE_NONE:
            continue
        keys.append(String("s") if call.keys[k] == "shape" else call.keys[k].copy())
        values.append(call.values[k].copy())
    if (name.startswith("fft.idct") or name.startswith("fft.idst")) and "norm" not in keys:
        keys.append(String("norm"))
        values.append(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, String("forward")))
    var own = RuleCall(name, keys, values, call.array_keys, call.array_inputs, call.in_shapes, call.in_ids, call.out_shape, call.output,
                       call.complex)
    own.door = call.door
    own.arguments = call.arguments.copy()
    own.in_complex = call.in_complex.copy()
    return own^


def _weighted(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """convolve and convolve_z (module note): a term for each array of weights."""
    var ix = call.array("x")
    var both = call.name == "fftpack.convolve.convolve_z"
    var weights: List[Int] = [call.array("omega_real" if both else "omega")]
    var turned: List[Bool] = [not both and call.truth("swap_real_imag", False)]
    if both:
        weights.append(call.array("omega_imag"))
        turned.append(True)
    if ix < 0 or call.output != 0 or call.complex or call.in_ids[ix] or call.in_shapes[ix].ndim < 1:
        return False
    var kept = List[Int]()
    var of_weights = False
    for k in range(len(weights)):  # small-loop(at most two)
        if weights[k] < 0 or call.in_ids[weights[k]] or call.in_shapes[weights[k]].ndim != 1:
            return False
        of_weights = of_weights or r.wants(weights[k])
        kept.append(r.keep_input(weights[k]) if r.wants(ix) else -1)
    var x = r.keep_input(ix) if of_weights else -1
    var rank = call.in_shapes[ix].ndim
    var n = call.in_shapes[ix].d[rank - 1]
    var g = r.gradient()
    var shape = r.backward.dims(g)
    var named = rule_mark(String("x"), 0) + ", " + rule_mark(String("omega"), 1)
    var of_x = r.backward.call(String("fftpack.rfft"), [x], rule_mark(String("x"), 0), shape) if of_weights else -1
    for k in range(len(weights)):  # small-loop(as above)
        var h = g
        if turned[k]:
            var one = r.backward.full([n], Float32(1.0 / Float64(n)))
            h = r.backward.call(String("fftpack.convolve.convolve"), [g, one], named + ", \"swap_real_imag\": true", shape)
        if r.wants(ix):
            r.give(ix, r.backward.call(String("fftpack.convolve.convolve"), [h, kept[k]], named, shape))
        if r.wants(weights[k]):
            var of_h = r.backward.call(String("fftpack.rfft"), [h], rule_mark(String("x"), 0), shape)
            var v = r.backward.mul(of_h, of_x)
            if n > 1:
                v = r.backward.ends(v, rank - 1, Float32(1), Float32(2), Float32(1) if n % 2 == 0 else Float32(2))
            r.give(weights[k], v)
    return True


def _ordered(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var rank = call.in_shapes[0].ndim
    if rank < 1 or call.out_shape.ndim != rank or call.complex:
        return False
    var axis = call.whole("axis", -1)
    if axis < 0:
        axis += rank
    if axis < 0 or axis >= rank:
        return False
    var n = call.out_shape.d[axis]
    var forward = call.name == "fftpack.rfft"
    var v = r.gradient()
    if n > 1:  # (the transform of one value is that value)
        var between = Float32(0.5) if forward else Float32(2)
        var last = Float32(1) if n % 2 == 0 else between
        if forward:
            v = r.backward.ends(v, axis, Float32(1), between, last)
        var shape = r.backward.dims(v)
        v = r.backward.call(String("fftpack.irfft") if forward else String("fftpack.rfft"), [v],
                            rule_mark(String("x"), 0) + ", \"axis\": " + String(axis), shape)
        if not forward:
            v = r.backward.ends(v, axis, Float32(1), between, last)
        v = r.backward.scale(v, Float32(n) if forward else Float32(1.0 / Float64(n)))
    v = r.backward.fit(v, axis, call.in_shapes[0].d[axis])
    r.give(0, v)
    return True


#: the numbers of an operator by their place in `_Numbers`: h or a, b, the period; and a number that is 0
comptime _FIRST = 0
comptime _SECOND = 1
comptime _PERIOD = 2
comptime _NONE = -1


struct _Numbers(Movable):
    """An operator's numbers as the backward's further calls are given them: a value of its program where the call gave a tensor, else the
    number itself; and the shape every call answers, x's, of pairs where x is complex."""
    var ids: List[Int]
    var texts: List[String]  # "" for a number that is not given
    var numbers: List[Float64]
    var shape: List[Int]
    var pairs: Bool

    def __init__(out self, pairs: Bool):
        self.ids = List[Int]()
        self.texts = List[String]()
        self.numbers = List[Float64]()
        self.shape = List[Int]()
        self.pairs = pairs

    def ask(self, mut p: RuleProgram, name: String, x: Int, params: List[String], which: List[Int], more: String) raises -> Int:
        """The operator `name` of `x`, its parameter params[k] the number which[k], over the same period; `more`: further members."""
        var args: List[Int] = [x]
        var members = rule_mark(String("x"), 0, self.pairs) + more
        for k in range(len(params) + 1):  # small-loop(at most three numbers)
            var last = k == len(params)
            var own = _PERIOD if last else which[k]
            var param = String("period") if last else params[k].copy()
            if own == _NONE:
                members += String(", \"") + param + "\": 0.0"
            elif self.ids[own] >= 0:
                args.append(self.ids[own])
                members += String(", \"") + param + "\": {\"@value\": " + String(len(args) - 1) + "}"
            elif self.texts[own].byte_length() > 0:
                members += String(", \"") + param + "\": " + self.texts[own]
        return p.call(String("fftpack.") + name, args, members, self.shape)

    def value(self, mut p: RuleProgram, own: Int) raises -> Int:
        """The number `own` as one value of the program."""
        if self.ids[own] >= 0:
            return p.reshape(self.ids[own], [1])
        return p.full([1], Float32(self.numbers[own]))


def _params(name: String) -> List[String]:
    """What the operator `name` calls its numbers before the period."""
    var names = List[String]()
    if name == "tilbert" or name == "itilbert":
        names.append(String("h"))
    elif name != "diff" and name != "hilbert" and name != "ihilbert":
        names.append(String("a"))
        if name != "shift":
            names.append(String("b"))
    return names^


def _operator(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var ix = call.array("x")
    if ix < 0 or call.output != 0 or call.in_ids[ix] or call.out_shape.ndim != call.in_shapes[ix].ndim or call.array("order") >= 0:
        return False
    for i in range(len(call.in_shapes)):  # small-loop(the node's inputs: x and the numbers that are tensors)
        if i not in call.array_inputs:
            return False
    var name = String(call.name[byte=8:call.name.byte_length()])
    var params = _params(name)
    var names: List[String] = [params[0].copy() if len(params) > 0 else String("a"), String("b"), String("period")]
    var at = List[Int]()
    var asked = False
    var o = _Numbers(call.complex)
    for k in range(3):  # small-loop(the operator's numbers)
        var i = call.array(names[k])
        if i >= 0 and (call.in_ids[i] or call.in_shapes[i].count() != 1):
            return False
        at.append(i)
        asked = asked or r.wants(i)
        var given = call.at(names[k])
        o.ids.append(r.keep_input(i) if i >= 0 else -1)
        o.texts.append(rule_number_text(call.values[given]) if i < 0 and given >= 0 else String(""))
        o.numbers.append(call.values[given].number if i < 0 and given >= 0 else 0.0)
    var order = call.whole("order", 1)
    var x = r.keep_input(ix) if asked and name != "diff" else -1
    var y = r.keep_answer() if asked and name == "diff" else -1
    var g = r.gradient()
    o.shape = r.backward.dims(g)
    for k in range(3):  # small-loop(as above; of no axis: a tensor with one reaches a call as a list)
        if o.ids[k] >= 0:
            o.ids[k] = r.backward.reshape(o.ids[k], List[Int]())
    if r.wants(ix):
        r.give(ix, _transposed(r.backward, name, params, order, o, g))
    if not asked:
        return True
    var period = o.value(r.backward, _PERIOD)
    if name == "diff":  # (the answer is (1 / period)^order times what the period does not move)
        var both = r.backward.sum(r.backward.line(r.backward.mul(g, y)), [0])
        r.give(at[_PERIOD], r.backward.div(r.backward.scale(both, Float32(-order)), period))
        return True
    var of_period = -1
    for k in range(len(params)):  # small-loop(h, or a and b)
        if not r.wants(at[k]) and not r.wants(at[_PERIOD]):
            continue
        var slope = _slope(r.backward, name, params, o, g, x, k)
        r.give(at[k], slope)
        var part = r.backward.mul(slope, o.value(r.backward, k))
        of_period = part if of_period < 0 else r.backward.add(of_period, part)
    if r.wants(at[_PERIOD]):
        r.give(at[_PERIOD], r.backward.div(r.backward.scale(of_period, Float32(-1)), period))
    return True


def _transposed(mut p: RuleProgram, name: String, params: List[String], order: Int, o: _Numbers, g: Int) raises -> Int:
    """The gradient in x: the transposed operator of g (module note)."""
    var which: List[Int] = [_FIRST, _SECOND]
    if name == "shift":
        var back = String(", \"a\": ") + json_float_text(-o.numbers[_FIRST])
        if o.ids[_FIRST] >= 0:
            back = String(", \"a\": {\"@value\": 1}")
            var args: List[Int] = [g, p.scale(o.ids[_FIRST], Float32(-1))]
            var members = rule_mark(String("x"), 0, o.pairs) + back
            if o.ids[_PERIOD] >= 0:
                args.append(o.ids[_PERIOD])
                members += ", \"period\": {\"@value\": 2}"
            elif o.texts[_PERIOD].byte_length() > 0:
                members += String(", \"period\": ") + o.texts[_PERIOD]
            return p.call(String("fftpack.shift"), args, members, o.shape)
        return o.ask(p, name, g, List[String](), which, back)
    var more = String(", \"order\": ") + String(order) if name == "diff" else String("")
    var v = o.ask(p, name, g, params, which, more)
    var itself = name == "ss_diff" or name == "cc_diff" or (name == "diff" and order % 2 == 0)
    return v if itself else p.scale(v, Float32(-1))


def _slope(mut p: RuleProgram, name: String, params: List[String], o: _Numbers, g: Int, x: Int, k: Int) raises -> Int:
    """The gradient, one value, in the operator's number k, h or a (0) or b (1): g with the derivative of its factors applied to x
    (module note IN THEIR NUMBERS)."""
    var both: List[String] = [String("a"), String("b")]
    var one: List[String] = [String("h")]
    var pair: List[Int] = [_FIRST, _SECOND]
    var low: List[Int] = [_NONE, _FIRST]
    var made: Int
    var sign = Float32(1)
    if name == "tilbert" or name == "itilbert":
        var inner = String("cs_diff") if name == "tilbert" else String("cc_diff")
        made = o.ask(p, inner, o.ask(p, inner, x, both, low, String("")), both, low, String(""))
        sign = Float32(1) if name == "tilbert" else Float32(-1)
    elif name == "shift":
        made = o.ask(p, name, x, params, pair, String(""))
    elif k == 0:
        var inner = String("ss_diff")
        if name == "sc_diff":
            inner = String("cc_diff")
        elif name == "ss_diff":
            inner = String("cs_diff")
        elif name == "cc_diff":
            inner = String("sc_diff")
        made = o.ask(p, inner, x, both, pair, String(""))
        sign = Float32(-1) if name == "cs_diff" or name == "cc_diff" else Float32(1)
    else:
        var sine = name == "cs_diff" or name == "ss_diff"  # (sinh is what b divides by)
        made = o.ask(p, String("tilbert") if sine else String("itilbert"), o.ask(p, name, x, both, pair, String("")), one, [_SECOND],
                     String(""))
        sign = Float32(1) if sine else Float32(-1)
    made = o.ask(p, String("diff"), made, List[String](), pair, String(""))
    var total = p.scale(p.sum(p.line(p.mul(g, made)), [0]), sign)
    var axis = len(o.shape) - (2 if o.pairs else 1)
    var n = o.shape[axis]
    var hyperbolic = name == "ss_diff" or name == "cc_diff"
    if n % 2 == 0 and (hyperbolic or name == "shift"):  # the frequency n / 2, which a first derivative leaves out
        var signs = _formula(p, String("1-2*(k-2*floor(0.5*k))"), [String("k")], [_counting(p, n)], List[String]())[0]
        if o.pairs:
            signs = p.reshape(signs, [n, 1])
        var text = String("p=t*a;q=t*b;")
        if name == "shift":
            text += "0-t*sin(p)"
        else:
            # (g and h the signs of p and q, 1 at 0: with sign and abs, whose slopes at 0 are 0, sinh had the slope 0 there, and the
            # second derivative of a function whose a or b is 0 was wrong. Audit w1430)
            text += "g=where(ge(p,0),1,-1);h=where(ge(q,0),1,-1);P=g*p;Q=h*q;U=exp(-2*P);V=exp(-2*Q);E=exp(P-Q);"
            if name == "ss_diff":
                text += "t*E*h*(1+U)/(1-V)" if k == 0 else "0-t*E*g*(1-U)*(1+V)/((1-V)*(1-V))"
            else:
                text += "t*E*g*(1-U)/(1+V)" if k == 0 else "0-t*E*h*(1+U)*(1-V)/((1+V)*(1+V))"
        var top = _top(p, o, n)
        var second = o.value(p, _SECOND) if hyperbolic else top
        var moved = _formula(p, text, [String("t"), String("a"), String("b")], [top, o.value(p, _FIRST), second], List[String]())[0]
        total = p.add(total, p.mul(_met(p, p.mul(g, signs), p.mul(x, signs), axis, n), moved))
    if name == "ss_diff":  # the frequency 0, whose factor is a / b
        var moved = _formula(p, String("1/b") if k == 0 else String("0-a/(b*b)"), [String("a"), String("b")],
                             [o.value(p, _FIRST), o.value(p, _SECOND)], List[String]())[0]
        total = p.add(total, p.mul(_met(p, g, x, axis, n), moved))
    return total


def _top(mut p: RuleProgram, o: _Numbers, n: Int) raises -> Int:
    """The frequency n / 2 in radians, one value: pi n over the period."""
    if o.ids[_PERIOD] < 0 and o.texts[_PERIOD].byte_length() == 0:
        return p.full([1], Float32(n // 2))
    var turn = p.full([1], Float32(3.141592653589793 * Float64(n)))
    return p.div(turn, o.value(p, _PERIOD))


def _met(mut p: RuleProgram, g: Int, x: Int, axis: Int, n: Int) raises -> Int:
    """The sums of g and of x along `axis`, multiplied line by line and added up over n: one frequency's share of <g, x>, one value."""
    var both = p.mul(p.sum(g, [axis]), p.sum(x, [axis]))
    return p.scale(p.sum(p.line(both), [0]), Float32(1.0 / Float64(n)))
