# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""AN OPTION'S PRICE, ITS GREEKS AND ITS IMPLIED VOLATILITY (audit w1097a, 2026-12-29; docs/plans/SCIENTIFIC_COMPOSITION.md part (d),
T4; beside the functions since lane w1110e, answered by mcrisk/rule_rows_mcrisk.mojo). A price's gradients (mcrisk/bs.mojo) are the
Greeks, in their units: delta; vega and rho a percentage point (times 100); theta a calendar day, of a time that runs down (times
-365). In the strike and in the yield they are the Greeks too:
  dV/dK = -100 rho / (K t),   dV/dq = -t S delta
The Greeks' own are expressions of d1 and d2, read by autograd/function_rules_expr.mojo. The implied volatility s of a price P
solves V(s) = P, so by the implicit function theorem ds/dP = 1 / V_s and ds/dz = -V_z / V_s, V_s = 100 vega at the answer.
Refused where the time or the volatility is not positive (d1 is infinite), and where vega is 0.

CARE: `options_find` is a pass over a short table, once per function node per session; the programs are built once per binding.
State: none. Unsafe memory operations: none."""
from autograd.function_rule_calls import rule_reads_all
from autograd.function_rule_kit import RuleBuild, RuleCall, RuleProgram, rule_mark, RULE_EQ
from autograd.function_rule_steps import _formula, _not_positive, _spread
from autograd.rule_text import rule_cut, rule_row

comptime OPTIONS_RULE = 8961

#: a Greek as an expression of its arguments; w is 1 for a call and -1 for a put, E the parts they share
comptime _GREEK_PARTS = "V=sigma*sqrt(t);a=(log(S/K)+(r-q+0.5*sigma*sigma)*t)/V;b=a-V;X=S*exp(-q*t);Y=K*exp(-r*t);N=0.3989422804014327*exp(-0.5*a*a);"
comptime GREEKS: StaticString = """
mcrisk.delta|w*exp(-q*t)*ndtr(w*a)
mcrisk.gamma|exp(-q*t)*N/(S*V)
mcrisk.vega|0.01*X*N*sqrt(t)
mcrisk.theta|(w*q*X*ndtr(w*a)-w*r*Y*ndtr(w*b)-0.5*X*N*sigma/sqrt(t))/365
mcrisk.rho|0.01*w*t*Y*ndtr(w*b)
"""


def options_find(name: String) raises -> Int:
    """The rule of function `name`, -1 for a function without one here."""
    if name == "mcrisk.black_scholes" or name == "mcrisk.black_scholes_merton" or name == "mcrisk.implied_volatility":
        return OPTIONS_RULE
    var row = String("")
    return OPTIONS_RULE if rule_row(GREEKS, name, row) >= 0 else -1


def options_words(name: String) raises -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if options_find(name) < 0:
        return String("")
    return String(". Its rule serves every number of the options, all calls or all puts (one flag): gradients with respect to "
                  + "whichever of price, S, K, t, r, sigma and q it takes")


def _greek(mut p: RuleProgram, name: String, args: List[Int], members: String, dims: List[Int]) raises -> Int:
    return p.call(String("mcrisk.") + name, args, members, dims)


def options_rule(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """The programs of a price, a Greek or an implied volatility into `r`; False: no rule for these arguments."""
    if call.output != 0 or call.complex or not rule_reads_all(call):
        return False
    var at = call.at("flag")
    if at < 0 or len(call.values[at].texts) > 0:
        return False  # (a flag an option)
    var flag = call.text("flag", String(""))
    if flag != "c" and flag != "p":
        return False
    var row = String("")
    var greek = rule_row(GREEKS, call.name, row) >= 0
    var implied = call.name == "mcrisk.implied_volatility"
    var names: List[String] = [String("S"), String("K"), String("t"), String("r"), String("sigma"), String("q")]
    var inputs = List[Int]()
    for k in range(6):  # small-loop(the numbers of an option)
        inputs.append(call.array(names[k]))
        if inputs[k] < 0 and k < 5 and not (implied and k == 4):
            return False
    var price = call.array("price")
    if implied and price < 0:
        return False
    # the guard: a time or a volatility that is not above 0, an answer that is no number
    var bad = r.bad_answer(False)
    var fails = r.guard.worst(bad)
    var time = r.guard.values(inputs[2], call.in_ids[inputs[2]])
    var no_time = _not_positive(r.guard, time)
    fails = r.guard.add(fails, no_time)
    var spread = r.n if implied else inputs[4]
    if not implied:
        spread = r.guard.values(spread, call.in_ids[spread])
    var no_spread = _not_positive(r.guard, spread)
    fails = r.guard.add(fails, no_spread)
    var members = String("\"flag\": \"") + flag + "\""
    if implied:
        # (an option no volatility fits answered NaN: it is refused above, and its vega is asked at 1)
        var itself = r.guard.compare(RULE_EQ, r.n, r.n)
        var one = r.guard.number(r.n, Float32(1))
        var known = r.guard.pick(itself, r.n, one)
        var asked = List[Int]()
        var said = members.copy()
        for k in range(6):  # small-loop(as above)
            if k != 4 and inputs[k] < 0:
                continue
            said += ", " + rule_mark(names[k], len(asked))
            asked.append(known if k == 4 else inputs[k])
        var steep = _greek(r.guard, String("vega"), asked, said, call.out_shape.dims())
        var flat = _not_positive(r.guard, steep)
        fails = r.guard.add(fails, flat)
    r.refuse_if(fails, String("a time or a volatility is not positive, the answer is not finite, or the price does not move with the ")
                + "volatility")
    var values = List[Int]()
    for k in range(6):  # small-loop(as above)
        if implied and k == 4:
            values.append(r.keep_answer())
        else:
            values.append(r.keep_input(inputs[k]) if inputs[k] >= 0 else -1)
    var g = r.gradient()
    ref p = r.backward
    var args = List[Int]()
    for k in range(6):  # small-loop(as above)
        if values[k] < 0:
            continue
        if not (implied and k == 4):
            values[k] = p.values(values[k], call.in_ids[inputs[k]])
        members += ", " + rule_mark(names[k], len(args))
        args.append(values[k])
    var dims = call.out_shape.dims()
    if greek:
        if values[5] < 0:
            var no_axes = List[Int]()
            values[5] = p.full(no_axes, Float32(0))
        names.append(String("G"))
        values.append(g)
        var by = List[String]()
        var to = List[Int]()
        for k in range(6):  # small-loop(as above)
            if r.wants(inputs[k]):
                by.append(names[k].copy())
                to.append(inputs[k])
        var text = String("w=1;" if flag == "c" else "w=-1;") + _GREEK_PARTS + "G*(" + rule_cut(row, ord("|"))[1] + ")"
        var made = _formula(p, text, names, values, by)
        for k in range(len(by)):  # small-loop(the numbers that need a gradient)
            var whole = _spread(p, made[k], dims)
            r.give(to[k], whole)
        return True
    # what each partial derivative of the price is multiplied by: G, or -G over the price's slope in the volatility
    var by_price = g
    if implied:
        var steep = _greek(p, String("vega"), args, members, dims)
        var slope = p.scale(steep, Float32(100))
        var share = p.div(g, slope)
        r.give(price, share)
        by_price = p.scale(share, Float32(-1))
    if r.wants(inputs[0]) or r.wants(inputs[5]):
        var delta = _greek(p, String("delta"), args, members, dims)
        var moved = p.mul(by_price, delta)
        r.give(inputs[0], moved)
        if r.wants(inputs[5]):
            var discount = p.mul(values[2], values[0])
            var part = p.mul(moved, discount)
            var less = p.scale(part, Float32(-1))
            r.give(inputs[5], less)
    if r.wants(inputs[1]) or r.wants(inputs[3]):
        var rho = _greek(p, String("rho"), args, members, dims)
        var unit = p.scale(rho, Float32(100))
        var moved = p.mul(by_price, unit)
        r.give(inputs[3], moved)
        if r.wants(inputs[1]):
            var both = p.mul(values[1], values[2])
            var part = p.div(moved, both)
            var less = p.scale(part, Float32(-1))
            r.give(inputs[1], less)
    if r.wants(inputs[2]):
        var theta = _greek(p, String("theta"), args, members, dims)
        var year = p.scale(theta, Float32(-365))
        var moved = p.mul(by_price, year)
        r.give(inputs[2], moved)
    if not implied and r.wants(inputs[4]):
        var vega = _greek(p, String("vega"), args, members, dims)
        var unit = p.scale(vega, Float32(100))
        var moved = p.mul(by_price, unit)
        r.give(inputs[4], moved)
    return True
