# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DERIVATIVE RULES OF scipy.fftpack's FUNCTIONS IN x (lane w1288), answered by signal/rule_rows_signal.mojo. Every one is linear
in x, so its gradient is the transposed map of the answer's.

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
  convolve.convolve   (22523)   y = Q (omega (P x)), Q = n irfft = P^T (1 / w): with weights place by place its map is its own
        transpose, so the gradient in x is convolve(G, omega); in omega it is (1 / w) (P G) (P x), summed over the lines. With
        swap_real_imag the weights are followed by the exchange E of the two parts of each frequency, its own transpose, which
        leaves 1 / w as it is: the same two formulas with H, P H = E P G, for G: H = convolve(G, 1 / n everywhere, swap_real_imag).
        convolve_z is the sum of one of each.

rfftfreq and fftfreq have a rule in d (x_fft/rules_grids.mojo).

CARE: once per node and set of shapes. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleBuild, RuleCall, rule_mark, rule_number_text
from core.member_schema_types import SCHEMA_VALUE_NONE, SCHEMA_VALUE_TEXT, SchemaValue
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
    if fn_pack_find(name) == _OPERATOR and name != "fftpack.hilbert" and name != "fftpack.ihilbert":
        return String(". Its rule serves x: the operator's own numbers are settings")
    return String("")


def fn_pack_rule(rule: Int, call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """The programs of `rule` for this node into `r`; False: no rule for these arguments (module note)."""
    if rule == _WEIGHTED:
        return _weighted(call, r)
    # (one input, x: an operator's number given as a tensor has no rule, and is refused by its name)
    if call.output != 0 or len(call.array_keys) != 1 or len(call.in_shapes) != 1 or call.in_ids[0]:
        return False
    if rule == _SAME:
        var own = _as_fft(call)
        return fn_linear_rule(fn_linear_find(own.name), own, r)
    if rule == _ORDERED:
        return _ordered(call, r)
    return _operator(call, r)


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


def _operator(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    if call.out_shape.ndim != call.in_shapes[0].ndim:
        return False
    var name = call.name.copy()
    var members = rule_mark(String("x"), 0, call.complex)
    var names: List[String] = [String("order"), String("h"), String("b"), String("period")]
    for k in range(len(names)):  # small-loop(the operator's settings)
        var at = call.at(names[k])
        if at >= 0:
            members += ", \"" + names[k] + "\": " + rule_number_text(call.values[at])
    var at = call.at("a")
    var g = r.gradient()
    if name == "fftpack.shift":
        if at < 0:
            return False
        var back = SchemaValue(call.values[at].kind, -call.values[at].number, String(""))
        members += ", \"a\": " + rule_number_text(back)
    elif at >= 0:
        members += ", \"a\": " + rule_number_text(call.values[at])
    var shape = r.backward.dims(g)
    var v = r.backward.call(name, [g], members, shape)
    var itself = name == "fftpack.shift" or name == "fftpack.ss_diff" or name == "fftpack.cc_diff"
    if name == "fftpack.diff":
        itself = call.whole("order", 1) % 2 == 0
    if not itself:
        v = r.backward.scale(v, Float32(-1))
    r.give(0, v)
    return True
