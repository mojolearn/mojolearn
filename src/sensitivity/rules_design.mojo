# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DERIVATIVE RULES OF THE DESIGN OF EXPERIMENTS (sensitivity/rules_sensitivity.mojo `SensitivityRules` numbers them and is their one
door). With g the gradient of the answer:

  design.optimality                 in F, read as the mean S of it and its transpose: 'D' g S^-1, 'A' - g S^-2, 'E' g v v', v the unit
                                    eigenvector of the smallest eigenvalue (linalg.inv, linalg.eigh, whose own rules make these twice
                                    differentiable). Where that eigenvalue is a double one 'E' has no derivative, only the slopes of the
                                    vector that was found
  design.select                     value and fisher in jac (or, of a program, in x), sigma and prior, the set that was taken held: it changes
                                    at jumps alone, and between two of them the best value's slope is that of the set that has it (the
                                    envelope theorem). fisher is the prior and J' C J, C how often each row's candidate was taken, and value
                                    its criterion; on to x as the Fisher matrix' own rule goes (rules_identify.mojo `RowsGiven`)
  design.expected_information_gain  both bounds in Y, sigma and log_weights: design.expected_information_gain_backward of the same draws

select's indices are int64; a session holds them as int32 words, cast once (autograd/function_node.mojo `fn_tensor_form` FN_T_IDS_CAST, which a
candidate's number under 2^31 passes whole), so `keep_whole_output` reads them as it does an int32 answer.

CARE: once per node, output and set of shapes; the loops are over axes and options. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RULE_EQ, RuleBuild, RuleCall, RuleProgram, rule_mark
from autograd.function_rule_steps import _counting
from core.native_json_value import JsonDoc, json_member, json_write
from optimize.rule_arguments import rule_opened
from sensitivity.rules_identify import RowsGiven, _axis_of, _column, _to_deviations


def design_words(name: String) -> String:
    """What a refusal adds. Error path only."""
    if name == "sensitivity.design.select":
        return String(". Its rule serves value and fisher in jac, sigma and prior, and in x with func, of the set that was taken; the indices and "
                      + "the counts have none")
    if name == "sensitivity.design.expected_information_gain_backward":
        return String(". It is itself the gradient of sensitivity.design.expected_information_gain")
    return String("")


def _slope(mut p: RuleProgram, which: String, matrix: Int, weight: Int) raises -> Int:
    """The gradient of the criterion `which` in each symmetric matrix of a stack, times `weight`, the stack's extents and two of 1."""
    var dims = p.dims(matrix)
    if which == "E":
        var values = dims.copy()
        _ = values.pop()
        var found = p.call(String("linalg.eigh"), [matrix], rule_mark(String("a"), 0), values)
        var least = p.narrow(p.output(found, 1, dims), -1, 0, 1)
        return p.mul(p.matmul(least, p.transpose(least)), weight)
    var inverse = p.call(String("linalg.inv"), [matrix], rule_mark(String("a"), 0), dims)
    if which == "A":
        return p.scale(p.mul(p.matmul(inverse, inverse), weight), Float32(-1))
    return p.mul(inverse, weight)


def rule_optimality(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var fisher = call.array("fisher")
    if fisher < 0:
        return False
    var ones = call.in_shapes[fisher].dims()  # (the answer's extents and two of 1)
    ones[len(ones) - 1] = 1
    ones[len(ones) - 2] = 1
    var kept = r.keep_input(fisher)
    var g = r.gradient()
    ref p = r.backward
    var read_as = p.scale(p.add(kept, p.transpose(kept)), Float32(0.5))
    var made = _slope(p, call.text("criterion", "D"), read_as, p.reshape(g, ones))
    r.give(fisher, made)
    r.refuse_answer(False, String("the matrix has no inverse, or a number of it is not finite, and the criterion has no derivative"))
    return True


def rule_select(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """Of value (output 1) or fisher (2)."""
    var jac = call.array("jac")
    var x = call.array("x")
    var sigma = call.array("sigma")
    var prior = call.array("prior")
    if (jac < 0 and x < 0) or (call.output != 1 and call.output != 2):
        return False
    var k = call.whole("k", 1)
    var before = 1
    var after = 1
    var n = 0
    var d = 0
    if jac >= 0:
        var axis = _axis_of(call, jac)
        var rank = call.in_shapes[jac].ndim
        var own = call.whole("candidate_axis", 1 if axis == 0 else 0)
        if own < 0:
            own += rank
        n = call.in_shapes[jac].d[own]
        d = call.in_shapes[jac].d[axis]
        for j in range(rank):  # small-loop(jac's axes)
            if j != axis and j != own:
                if j < own:
                    before *= call.in_shapes[jac].d[j]
                else:
                    after *= call.in_shapes[jac].d[j]
    else:
        d = call.in_shapes[x].count()
    var given = RowsGiven(call, r, d)
    if given.kept < 0:
        return False
    if jac < 0:
        n = given.n  # (each value of func is a candidate)
    var many = given.n
    var kept_sigma = r.keep_input(sigma) if sigma >= 0 else -1
    var taken = r.keep_whole_output(0, [k])
    var matrix = r.keep_output(2, [d, d]) if call.output == 1 else -1
    var g = r.gradient()
    ref p = r.backward
    var slope = g
    if call.output == 1:
        slope = _slope(p, call.text("criterion", "D"), matrix, p.reshape(g, [1, 1]))
    var both = p.add(slope, p.transpose(slope))
    # how often each row's candidate was taken; the rows of the others are 0, whatever stands in them
    var places = p.reshape(_counting(p, n), [n, 1])
    var counts = p.sum(p.compare(RULE_EQ, places, p.reshape(taken, [1, k])), [1])
    var spread = p.mul(p.reshape(counts, [1, n, 1]), p.full([before, n, after], Float32(1)))
    var times = p.reshape(spread, [many, 1])
    var rows = p.pick(times, given.rows(p), p.full([many, d], Float32(0)))
    var deviations = -1
    if sigma >= 0:
        deviations = _column(p, kept_sigma)
        rows = p.div(rows, deviations)
    var pulled = p.matmul(p.mul(rows, times), both)
    var to_prior = p.scale(both, Float32(0.5))
    if sigma >= 0:
        var sums = p.sum(p.mul(pulled, rows), [1])
        _to_deviations(r, call, sigma, sums, deviations)
        pulled = r.backward.div(pulled, deviations)
    given.give(call, r, pulled)
    if prior >= 0:
        r.give(prior, to_prior)
    r.refuse_answer(False, String("the set does not determine every parameter, or a number of it is not finite, and has no derivative"))
    return True


def rule_gain(call: RuleCall, mut r: RuleBuild, arguments: String) raises -> Bool:
    """Of lower (output 0) or upper (1)."""
    var y = call.array("Y")
    var sigma = call.array("sigma")
    var weights = call.array("log_weights")
    var doc = JsonDoc()
    var root = rule_opened(arguments, doc)
    if y < 0 or root < 0 or call.output > 1:
        return False
    var given: List[Int] = [r.keep_input(y)]
    var said = rule_mark(String("Y"), 0)
    if sigma >= 0:
        said += ", " + rule_mark(String("sigma"), len(given))
        given.append(r.keep_input(sigma))
    if weights >= 0:
        said += ", " + rule_mark(String("log_weights"), len(given))
        given.append(r.keep_input(weights))
    var options: List[String] = [String("num_draws"), String("seed")]
    for k in range(len(options)):  # small-loop(the options that say which draws, as they were written)
        var at = json_member(doc, root, options[k])
        if at >= 0:
            var bytes = List[UInt8]()
            json_write(doc, at, bytes)
            said += ", \"" + options[k] + "\": " + String(from_utf8=Span(bytes))
    said += String(", \"bound\": \"upper\"") if call.output == 1 else String(", \"bound\": \"lower\"")
    said += ", " + rule_mark(String("grad"), len(given))
    given.append(r.gradient())
    ref p = r.backward
    var made = p.call(String("sensitivity.design.expected_information_gain_backward"), given, said, call.in_shapes[y].dims())
    var to_sigma = -1
    if r.wants(sigma):
        to_sigma = p.reshape(p.output(made, 1, [call.in_shapes[sigma].count()]), call.in_shapes[sigma].dims())
    var to_weights = -1
    if r.wants(weights):
        to_weights = p.output(made, 2, call.in_shapes[weights].dims())
    r.give(y, made)
    if to_sigma >= 0:
        r.give(sigma, to_sigma)
    if to_weights >= 0:
        r.give(weights, to_weights)
    r.refuse_answer(False, String("a design's bound is not finite, and has no derivative"))
    return True
