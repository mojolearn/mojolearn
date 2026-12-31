# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRADIENT OF odr.odr's beta AND delta inside a recorded program, in x, y, we, wd and extra_args: ONE call of odr.odr_vjp with the node's own
arguments and the gradient that reached the answer, the implicit function rule at the fit (odr/adjoint_cells.mojo; docs/families/odr.md derives
it).

WHAT THE BACKWARD COSTS. It keeps the tensors the call was given and beta. The fit is made again from that beta, so a few iterations (the errors of
x are found again from it, each observation's by itself) and not the first fit's; then one launch of p + m derivative sweeps an observation, one
Cholesky factor of p x p, and one launch more. The fit's own triangle is of J' W J and the solve needs the whole Hessian, J' W J and the curvature of
the model times the errors left: another matrix, whose factor no part of the fit has. It is the elimination's own form, an observation's corrections
taken out by themselves, so its cost grows with n alone.

The start, the scales, the steps of differences, what is held and delta0 shape the way to the answer and not the answer, so they have no gradient:
refused by name. The product takes the exact derivatives, whatever steps the fit took its own with.

CARE: once per node, output and set of shapes. A call that asks no gradient pays nothing. State: none. Unsafe memory operations: none."""
from core.native_json_value import JSON_OBJECT, JsonDoc, json_count, json_item, json_kind, json_member, json_write
from autograd.function_rule_kit import RuleBuild, RuleCall, rule_mark
from optimize.rule_arguments import rule_named_only, rule_opened

comptime ODR_RULE = 21939
comptime _BETA = 0  # the places among odr's answers
comptime _DELTA = 3
comptime _NOT_FINITE = "the fit's answer is not finite, and has no derivative there"


def odr_rule_find(name: String) -> Int:
    return ODR_RULE if name == "odr.odr" else -1


def odr_rule_words(name: String) -> String:
    """What a refusal adds. Error path only."""
    if name == "odr.odr":
        return String(". Its rule serves the answers beta and delta, in x, y, we, wd and extra_args; the start, the scales and the arguments that "
                      + "hold a parameter or a number of x fixed have no gradient")
    if name == "odr.odr_vjp":
        return String(". It is itself a gradient, and a second derivative of the fit is not offered")
    return String("")


def _passed_over(name: String) -> Bool:
    """The arguments of odr that odr_vjp does not take: they print and are None, or are of differences; and the program's own word, the
    device (autograd/function_rule_kit.mojo `RuleProgram.tail`)."""
    var left: List[String] = ["device", "full_output", "iprint", "errfile", "rptfile", "ndigit", "stpb", "stpd", "iwork"]
    for k in range(len(left)):  # small-loop(the few names)
        if name == left[k]:
            return True
    return False


def odr_rule(call: RuleCall, mut r: RuleBuild, arguments: String) raises -> Bool:
    """The rule's programs (module note). False: none for these arguments."""
    if call.output != _BETA and call.output != _DELTA:
        return False
    var allowed: List[String] = ["beta0", "y", "x", "we", "wd", "extra_args", "ifixx", "ifixb", "sclb", "scld", "work", "delta0",
                                 "stpb", "stpd"]
    var start = call.array("beta0")
    var x_at = call.array("x")
    if start < 0 or x_at < 0 or not rule_named_only(call, allowed):
        return False
    # the places of odr_vjp's answers
    var served: List[String] = ["x", "y", "extra_args", "we", "wd"]
    var places = List[Int]()
    var some = False
    for k in range(5):  # small-loop(the arguments with a gradient)
        places.append(call.array(served[k]))
        some = some or r.wants(places[k])
    if not some:
        return True  # (a start or a scale alone asks for a gradient: refused by its name)
    var doc = JsonDoc()
    var root = rule_opened(arguments, doc)
    if root < 0:
        return False
    var members = String("")
    var kept = List[Int]()  # the tensors handed on, in the order of the call's inputs
    for k in range(json_count(doc, root)):  # small-loop(the node's arguments)
        var name = doc.names[root][k].copy()
        if name == "beta0" or _passed_over(name):  # (beta0: below)
            continue
        var at = json_item(doc, root, k)
        if json_kind(doc, at) == JSON_OBJECT:
            if json_member(doc, at, "@value") >= 0:
                return False  # (a setting given as a tensor)
            if json_member(doc, at, "@input") >= 0:
                var which = call.array(name)
                if which < 0 or call.in_ids[which]:
                    return False
                members += rule_mark(name, len(kept)) + ", "
                kept.append(r.keep_input(which))
                continue
        var bytes = List[UInt8]()
        json_write(doc, at, bytes)
        members += String("\"") + name + "\": " + String(from_utf8=Span(bytes)) + ", "
    members += rule_mark(String("beta0"), len(kept)) + ", "
    kept.append(r.keep_answer() if call.output == _BETA else r.keep_output(_BETA, call.in_shapes[start].dims()))
    var given = r.gradient()
    ref p = r.backward
    members += rule_mark(String("grad_beta"), len(kept))
    if call.output == _BETA:
        kept.append(given)
    else:
        kept.append(p.full(call.in_shapes[start].dims(), Float32(0)))
        members += ", " + rule_mark(String("grad_delta"), len(kept))
        kept.append(given)
    var called = p.call(String("odr.odr_vjp"), kept, members, call.in_shapes[x_at].dims())
    var bars = List[Int]()
    for k in range(5):  # small-loop(the arguments with a gradient)
        if not r.wants(places[k]):
            bars.append(-1)
        elif k == 0:
            bars.append(called)
        else:
            bars.append(p.output(called, k, call.in_shapes[places[k]].dims()))
    for k in range(5):  # small-loop(as above)
        if bars[k] >= 0:
            r.give(places[k], bars[k])
    r.refuse_answer(False, String(_NOT_FINITE))
    return True
