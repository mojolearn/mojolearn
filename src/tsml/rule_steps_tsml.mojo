# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""STEPS THE TIME SERIES RULES SHARE (tsml/rules_tsml.mojo, tsml/rules_tsml_fits.mojo): a set of series in one shape, a setting of the
node handed on, the distances of two sets under the node's own metric, a call of a function's own adjoint, the shares of learned
shapelets, the greatest of runs. CARE: once per binding. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleBuild, RuleCall, rule_mark
from autograd.function_rule_state import RuleStatement
from core.member_schema_types import SCHEMA_VALUE_INT, SCHEMA_VALUE_TEXT, SchemaValue


def as_sets(mut s: RuleStatement, x: Int) raises -> Int:
    """A set of series as (series, times, d)."""
    var rank = s.p.rank(x)
    if rank == 1:
        return s.p.reshape(x, [1, s.p.dim(x, 0), 1])
    if rank == 2:
        return s.p.reshape(x, [s.p.dim(x, 0), s.p.dim(x, 1), 1])
    return x


def most_in_runs(mut s: RuleStatement, x: Int, width: Int, axis: Int) raises -> Int:
    """The greatest of every run of `width` numbers along `axis` of x, which is `width` - 1 shorter then: of runs of twice the length each
    time, and last of two that overlap, so log2(width) steps of x's size."""
    var made = x
    var span = 1
    while 2 * span <= width:  # small-loop(the doublings)
        var left = s.p.dim(made, axis) - span
        made = s.most_of(s.p.narrow(made, axis, 0, left), s.p.narrow(made, axis, span, left))
        span *= 2
    if span < width:
        var left = s.p.dim(made, axis) - (width - span)
        made = s.most_of(s.p.narrow(made, axis, 0, left), s.p.narrow(made, axis, width - span, left))
    return made


def learned_shares(mut s: RuleStatement, x: Int, shapelets: Int, weights: Int, bias: Int) raises -> Int:
    """The softmax of the shapelets' distances times the weights: shapelet_transform moves by its own rule."""
    var dims: List[Int] = [s.p.dim(x, 0), s.p.dim(shapelets, 0)]
    var apart = s.call(String("tsml.shapelet_transform"), [String("X"), String("shapelets")], [x, shapelets], dims)
    var scores = s.p.add(s.p.matmul(apart, weights), s.p.reshape(bias, [1, s.p.dim(bias, 0)]))
    var top = s.hold(s.p.largest(scores, [1]))
    var shares = s.exp(s.p.sub(scores, top))
    return s.p.div(shares, s.p.sum(shares, [1]))


def pulled_by(mut r: RuleBuild, adjoint: String, at: List[Int], kept: List[Int], theirs: List[String], grads: Int, settings: String,
              given_dims: List[Int], single: Bool, with_answer: String) raises:
    """The gradients of the first `grads` of the arrays `kept` (values of the backward; -1: not given), by the function `adjoint`, whose
    arrays are `theirs`, then (with_answer not empty) the answer under that name, then grad, in the shape given_dims: to the node's inputs
    `at`, -1 for an array that is none (a fitted one). `single`: the arrays are series, (times,) or (times, d), and the adjoint takes
    sets."""
    var answer = r.keep_answer() if with_answer.byte_length() > 0 else -1
    var g = r.gradient()
    ref p = r.backward
    var args = List[Int]()
    var members = String("")
    for k in range(len(kept)):  # small-loop(the arrays)
        if kept[k] < 0:
            continue
        var x = kept[k]
        if single:
            x = p.reshape(x, [1, p.dim(x, 0), p.dim(x, 1) if p.rank(x) == 2 else 1])
        members += rule_mark(theirs[k], len(args)) + ", "
        args.append(x)
    if answer >= 0:
        members += rule_mark(with_answer, len(args)) + ", "
        args.append(answer)
    members += rule_mark(String("grad"), len(args)) + settings
    args.append(p.reshape(g, given_dims))
    var called = p.call(adjoint, args, members, p.dims(args[0]))
    var made = 0
    for k in range(grads):  # small-loop(the arrays it moves with)
        if kept[k] < 0:
            continue
        var grad = called if made == 0 else p.output(called, k, p.dims(args[made]))
        made += 1
        if single:
            grad = p.reshape(grad, p.dims(kept[k]))
        r.give(at[k], grad)


def own_value(call: RuleCall, key: String, mut keys: List[String], mut values: List[SchemaValue]):
    """The node's own value of `key`, where it named one."""
    var k = call.at(key)
    if k >= 0:
        keys.append(key.copy())
        values.append(call.values[k].copy())


def metric_values(call: RuleCall, metric: String, mut keys: List[String], mut values: List[SchemaValue]):
    """The node's own settings of a distance: gamma of 'softdtw', the band of 'dtw'."""
    if metric == "softdtw":
        own_value(call, String("gamma"), keys, values)
        return
    own_value(call, String("global_constraint"), keys, values)
    own_value(call, String("sakoe_chiba_radius"), keys, values)
    own_value(call, String("itakura_max_slope"), keys, values)


def sets_apart(call: RuleCall, mut s: RuleStatement, x: Int, c: Int, metric: String) raises -> Int:
    """The distances of the sets x and c, (n, times, d) each, under `metric` with the node's own settings of it: (n of x, n of c)."""
    var dims: List[Int] = [s.p.dim(x, 0), s.p.dim(c, 0)]
    var keys = List[String]()
    var values = List[SchemaValue]()
    var name = String("tsml.cdist_soft_dtw") if metric == "softdtw" else String("tsml.cdist_dtw")
    if metric == "euclidean":  # (the alignment that stays on the diagonal)
        keys.append(String("global_constraint"))
        values.append(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, String("sakoe_chiba")))
        keys.append(String("sakoe_chiba_radius"))
        values.append(SchemaValue(SCHEMA_VALUE_INT, 0.0, Int64(0), String("")))
    else:
        metric_values(call, metric, keys, values)
    return s.call_with(name, [String("dataset1"), String("dataset2")], [x, c], keys, values, dims)
