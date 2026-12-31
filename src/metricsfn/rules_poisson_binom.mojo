# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE POISSON BINOMIAL LAW IN ITS PROBABILITIES (lane w882, 2026-12-25; with the laws' rules since lane w1110b, out of the
summary statistics' module): stats.poisson_binom.pmf, logpmf, cdf and sf in p, which has an axis of its own. The mass is linear
in each p_i, so its derivative is the mass at p_i = 1 less that at p_i = 0: two calls of the function. So are its cdf and sf,
sums of masses (lane w1106).

CARE: once per node and set of shapes. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleProgram, RuleCall, RuleBuild, RULE_EQ, RULE_LE, RULE_NE, rule_mark

# two session operations the kit has no method for (autograd/ops_api.mojo OPS_EXP)
comptime _EXP = 9

#: the least finite float32: only -inf is below it
comptime _LEAST = Float32(-3.4028234e38)


def fn_poisson_binom_find(name: String) -> Int:
    """0 when function `name` has its rule here, -1 when not (the rule's number is metricsfn/rule_rows_laws.mojo's). Once per
    function node per session."""
    if (name == "stats.poisson_binom.pmf" or name == "stats.poisson_binom.logpmf" or name == "stats.poisson_binom.cdf"
            or name == "stats.poisson_binom.sf"):
        return 0
    return -1


def fn_poisson_binom_words(name: String) -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    return String(". Its rule serves p; k and loc are whole numbers") if fn_poisson_binom_find(name) >= 0 else String("")


def fn_poisson_binom_rule(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """The derivative in p, whose last axis is the trials: the mass at p_i = 1 less that at p_i = 0, over the mass for logpmf (0
    where the mass is 0, as every law's). k and loc are whole numbers: no derivative."""
    var ki = call.array("k")
    var pi = call.array("p")
    var li = call.array("loc")
    if ki < 0 or pi < 0 or call.output != 0 or call.in_ids[pi] or r.wants(ki) or r.wants(li):
        return False
    if len(call.array_keys) != (3 if li >= 0 else 2) or call.in_shapes[pi].ndim < 1:
        return False
    var logarithm = call.name.endswith(".logpmf")
    var k = r.keep_input(ki)
    var probability = r.keep_input(pi)
    var loc = r.keep_input(li) if li >= 0 else -1
    var y = r.keep_answer() if logarithm else -1
    var g = r.gradient()
    var n = r.backward.dim(probability, -1)
    # one row a trial: p with that trial's own probability 0, then 1
    var dims = r.backward.lead(probability, 1)
    dims.append(1)
    dims.append(n)
    var line = r.backward.reshape(probability, dims)
    var others = r.backward.pattern(n, RULE_NE)
    var own = r.backward.pattern(n, RULE_EQ)
    var failed = r.backward.mul(line, others)
    var passed = r.backward.add(failed, own)
    var args: List[Int] = [_with_axis(r.backward, k, call.in_ids[ki]), failed]
    var members = rule_mark(String("k"), 0) + ", " + rule_mark(String("p"), 1)
    if li >= 0:
        args.append(_with_axis(r.backward, loc, call.in_ids[li]))
        members += ", " + rule_mark(String("loc"), 2)
    var each = call.out_shape.dims()
    each.append(n)
    var without = r.backward.call(call.name, args, members, each)
    args[1] = passed
    var with_it = r.backward.call(call.name, args, members, each)
    var last = call.out_shape.dims()
    last.append(1)
    var slope: Int
    if logarithm:
        var log_mass = r.backward.reshape(y, last)
        var gained = r.backward.sub(with_it, log_mass)
        var lost = r.backward.sub(without, log_mass)
        var more = r.backward._unary(_EXP, gained)
        var fewer = r.backward._unary(_EXP, lost)
        var change = r.backward.sub(more, fewer)
        var least = r.backward.number(log_mass, _LEAST)
        var outside = r.backward.compare(RULE_LE, log_mass, least)
        var none = r.backward.number(change, Float32(0))
        slope = r.backward.pick(outside, none, change)
    else:
        slope = r.backward.sub(with_it, without)
    var per = r.backward.reshape(g, last)
    var dp = r.backward.mul(slope, per)
    r.give(pi, dp)
    return True


def _with_axis(mut p: RuleProgram, v: Int, ids: Bool) raises -> Int:
    """v, as floating-point numbers, with one more axis of length 1 at its end."""
    var values = p.values(v, ids)
    var dims = p.dims(v)
    dims.append(1)
    return p.reshape(values, dims)
