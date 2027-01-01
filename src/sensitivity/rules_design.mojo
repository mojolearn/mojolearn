# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DERIVATIVE RULES OF THE DESIGN OF EXPERIMENTS (sensitivity/rules_sensitivity.mojo `SensitivityRules` numbers them and is their one
door). With g the gradient of the answer:

  design.optimality                 in F, read as the mean S of it and its transpose: 'D' g S^-1, 'A' - g S^-2, 'E' g v v', v the unit
                                    eigenvector of the smallest eigenvalue (linalg.inv, linalg.eigh, whose own rules make these twice
                                    differentiable). Where that eigenvalue is a double one 'E' has no derivative, only the slopes of the
                                    vector that was found
  design.expected_information_gain  both bounds in Y, sigma and log_weights: design.expected_information_gain_backward of the same draws
Refused in words: design.select, which answers places.

CARE: once per node, output and set of shapes; the loops are over axes and options. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleBuild, RuleCall, rule_mark
from core.native_json_value import JsonDoc, json_member, json_write
from optimize.rule_arguments import rule_opened


def design_words(name: String) -> String:
    """What a refusal adds. Error path only."""
    if name == "sensitivity.design.select":
        return String(". It answers which candidates to take; the weights of a continuous design are optimized through "
                      + "sensitivity.design.optimality")
    if name == "sensitivity.design.expected_information_gain_backward":
        return String(". It is itself the gradient of sensitivity.design.expected_information_gain")
    return String("")


def rule_optimality(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var fisher = call.array("fisher")
    if fisher < 0:
        return False
    var which = call.text("criterion", "D")
    var dims = call.in_shapes[fisher].dims()
    var d = dims[len(dims) - 1]
    var ones = dims.copy()  # (the answer's extents and two of 1)
    ones[len(ones) - 1] = 1
    ones[len(ones) - 2] = 1
    var kept = r.keep_input(fisher)
    var g = r.gradient()
    ref p = r.backward
    var read_as = p.scale(p.add(kept, p.transpose(kept)), Float32(0.5))
    var weight = p.reshape(g, ones)
    var made: Int
    if which == "E":
        var values = dims.copy()
        _ = values.pop()
        var found = p.call(String("linalg.eigh"), [read_as], rule_mark(String("a"), 0), values)
        var least = p.narrow(p.output(found, 1, dims), -1, 0, 1)
        made = p.mul(p.matmul(least, p.transpose(least)), weight)
    else:
        var inverse = p.call(String("linalg.inv"), [read_as], rule_mark(String("a"), 0), dims)
        if which == "A":
            made = p.scale(p.mul(p.matmul(inverse, inverse), weight), Float32(-1))
        else:
            made = p.mul(inverse, weight)
    r.give(fisher, made)
    r.refuse_answer(False, String("the matrix has no inverse, or a number of it is not finite, and the criterion has no derivative"))
    return True


def rule_gain(call: RuleCall, mut r: RuleBuild, arguments: String) raises -> Bool:
    """Of gain (output 0) or upper (1)."""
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
    said += ", \"bound\": \"upper\"" if call.output == 1 else ", \"bound\": \"lower\""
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
