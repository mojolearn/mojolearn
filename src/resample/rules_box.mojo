# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""resample.monte_carlo_integrate IN THE CORNERS OF ITS BOX, over autograd/function_rule_state.mojo; answered by
resample/rules_drawn.mojo. A drawn point is l + t (u - l), t the stream's own numbers in [0, 1), which no corner moves. With
w = u - l, V = w_1 w_2 and the draws' means T_1 = mean t_1, T_2 = mean t_2, T_12 = mean t_1 t_2,

  mean       'const' its own number;  'sum' l_1 + T_1 w_1 + l_2 + T_2 w_2;
             'product' l_1 l_2 + l_1 w_2 T_2 + l_2 w_1 T_1 + w_1 w_2 T_12
  integral   V times the mean
  closed_form   V;  V (l_1 + u_1 + l_2 + u_2) / 2;  (u_1^2 - l_1^2) (u_2^2 - l_2^2) / 4

THE DRAWS' MEANS are the function's own answers on the unit box, and on one twice as wide, with the same seed and first draw: they are
asked in the backward alone, two calls for a sum and three for a product.

CARE: once per node, output and set of shapes. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall
from autograd.function_rule_state import RuleStatement, stated_beside, stated_checked
from autograd.rule_text import rule_value_text as _value_text

comptime BOX_RULE = 22317


def box_words(name: String) -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if name != "resample.monte_carlo_integrate":
        return String("")
    return String(". Its rule serves lower and upper, given as tensors; the draws stand")


def _corner(call: RuleCall, mut s: RuleStatement, name: String) raises -> Int:
    """The two numbers of a corner, a tensor's or the call's; -1 for another count."""
    var given = s.arg(name)
    if given >= 0:
        return s.p.line(given) if s.p.shapes[given].count() == 2 else -1
    var at = call.at(name)
    if at < 0 or len(call.values[at].numbers) != 2:
        return -1
    return s.p.join([s.constant(call.values[at].numbers[0]), s.constant(call.values[at].numbers[1])], 0)


def _draws_mean(call: RuleCall, mut s: RuleStatement, integrand: String, upper: String) raises -> Int:
    """The mean of the integrand over the call's own draws on the box from (0, 0) to `upper`."""
    var words = String("\"integrand\": \"") + integrand + "\", \"lower\": [0.0, 0.0], \"upper\": " + upper
    for k in range(len(call.keys)):  # small-loop(the call's named values)
        if call.keys[k] == "n_samples" or call.keys[k] == "random_state" or call.keys[k] == "i_first":
            var fine = True
            words += String(", \"") + call.keys[k] + "\": " + _value_text(call.values[k], fine)
    var none = List[Int]()
    var asked = s.p.call(call.name, none, words, none)
    return s.p.reshape(s.p.output(asked, 1, none), [1])


def box_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The formula of the output asked for, -1 where these arguments have none here."""
    for k in range(len(s.array_keys)):  # small-loop(the call's tensors)
        if s.array_keys[k] != "lower" and s.array_keys[k] != "upper":
            return -1  # (how many draws, or their seed: which numbers are drawn)
    var low = _corner(call, s, String("lower"))
    var high = _corner(call, s, String("upper"))
    if low < 0 or high < 0 or call.output > 3:
        return -1
    var kind = call.text("integrand", String(""))
    if kind.byte_length() == 0:
        var code = call.whole("integrand", -1)
        kind = String("const") if code == 0 else (String("sum") if code == 1 else (String("product") if code == 2 else String("")))
    if kind != "const" and kind != "sum" and kind != "product":
        return -1
    var names: List[String] = [String("a"), String("b"), String("c"), String("d")]
    var given: List[Int] = [s.p.narrow(low, 0, 0, 1), s.p.narrow(low, 0, 1, 1), s.p.narrow(high, 0, 0, 1), s.p.narrow(high, 0, 1, 1)]
    var made: Int
    if call.output == 2 or (call.output == 3 and kind == "const"):
        made = s.formula(String("(c-a)*(d-b)"), names, given)
    elif call.output == 3 and kind == "sum":
        made = s.formula(String("0.5*(c-a)*(d-b)*(a+b+c+d)"), names, given)
    elif call.output == 3:
        made = s.formula(String("0.25*(c*c-a*a)*(d*d-b*b)"), names, given)
    else:
        var mean: Int
        if kind == "const":
            mean = s.p.full([1], Float32(1))
        else:
            var both = _draws_mean(call, s, String("sum"), String("[1.0, 1.0]"))
            var first = s.p.sub(_draws_mean(call, s, String("sum"), String("[2.0, 1.0]")), both)
            names.append(String("p"))
            names.append(String("q"))
            given.append(first)
            given.append(s.p.sub(both, first))
            if kind == "sum":
                mean = s.formula(String("a+p*(c-a)+b+q*(d-b)"), names, given)
            else:
                names.append(String("r"))
                given.append(_draws_mean(call, s, String("product"), String("[1.0, 1.0]")))
                mean = s.formula(String("a*b+a*(d-b)*q+b*(c-a)*p+(c-a)*(d-b)*r"), names, given)
        made = mean if call.output == 1 else s.p.mul(mean, s.formula(String("(c-a)*(d-b)"),
            [String("a"), String("b"), String("c"), String("d")], [given[0], given[1], given[2], given[3]]))
    stated_checked(s, made, s.answer)
    return stated_beside(s, made)
