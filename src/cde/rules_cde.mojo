# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRADIENTS OF mojolearn.cde INSIDE A RECORDED PROGRAM: each is ONE call of the function's own transpose with the node's own arguments
and the gradient that reached its answer. The derivations are in docs/families/cde.md.

  natural_cubic_coeffs, hermite_cubic_coefficients_with_backward_differences, linear_interpolation_coeffs    in x (interpolation_coeffs_vjp);
      a missing value has the gradient 0
  cubic_path, linear_path              in coeffs (the same numbers)
  path_evaluate                        in X (path_evaluate_vjp)
  cdeint                               in z0, args and X: the discrete adjoint of the steps taken, or with adjoint='continuous' the adjoint
                                       equations (cdeint_vjp); X's part is computed where it is asked for alone
  logsig_windows                       in x (logsig_windows_vjp)
  neural_cde_predict                   in weights and coeffs (neural_cde_predict_vjp)
  neural_cde_fit                       the last weights, in the first ones, coeffs and, for loss='mse', y (neural_cde_fit_vjp)

The knots and the times have no gradient: a backward that needs one is refused by its name. THE ARGUMENTS ARE HANDED ON AS THEY WERE
WRITTEN: numbers given in the call itself for a float64 array go as their text (dde/rules_dde.mojo has the reason).

THE GRADIENT NAMES the array argument of the transpose that is the gradient in the answer. CARE: once per node and set of shapes. State: none.
Unsafe memory operations: none."""
from core.native_json_value import JSON_ARRAY, JSON_OBJECT, JsonDoc, json_count, json_item, json_kind, json_member, json_write
from autograd.function_rule_kit import RuleBuild, RuleCall, rule_mark
from optimize.rule_arguments import rule_named_only, rule_opened

comptime CDE_RULE_NATURAL = 22720
comptime CDE_RULE_HERMITE = 22721
comptime CDE_RULE_LINEAR = 22722
comptime CDE_RULE_HELD = 22723
comptime CDE_RULE_EVALUATE = 22724
comptime CDE_RULE_CDEINT = 22725
comptime CDE_RULE_LOGSIG = 22726
comptime CDE_RULE_NEURAL = 22727
comptime CDE_RULE_FIT = 22728
comptime _LAST = CDE_RULE_FIT

comptime _NOT_FINITE = "a state of the answer is not finite (a trajectory stopped before the last time), and has no derivative: looser tolerances, or times every trajectory reaches"


def cde_rule_find(name: String) -> Int:
    if not name.startswith("cde."):
        return -1
    if name == "cde.natural_cubic_coeffs":
        return CDE_RULE_NATURAL
    if name == "cde.hermite_cubic_coefficients_with_backward_differences":
        return CDE_RULE_HERMITE
    if name == "cde.linear_interpolation_coeffs":
        return CDE_RULE_LINEAR
    if name == "cde.cubic_path" or name == "cde.linear_path":
        return CDE_RULE_HELD
    if name == "cde.path_evaluate":
        return CDE_RULE_EVALUATE
    if name == "cde.cdeint":
        return CDE_RULE_CDEINT
    if name == "cde.logsig_windows":
        return CDE_RULE_LOGSIG
    if name == "cde.neural_cde_predict":
        return CDE_RULE_NEURAL
    if name == "cde.neural_cde_fit":
        return CDE_RULE_FIT
    return -1


def cde_rule_holds(rule: Int) -> Bool:
    return rule >= CDE_RULE_NATURAL and rule <= _LAST


def cde_rule_words(name: String) -> String:
    """What a refusal adds. Error path only."""
    if name == "cde.cdeint":
        return String(". Its rule serves gradients with respect to z0, args and X; the times of t and the path's knots have none")
    if name == "cde.neural_cde_fit":
        return String(". Its rule serves the last weights, with respect to the first ones, the paths and, for loss='mse', the targets; a class has "
                      + "no gradient, and neither have the losses it answers")
    if name.startswith("cde.") and name.endswith("_vjp"):
        return String(". It is itself a gradient, and a second derivative is not offered")
    if name.startswith("cde."):
        return String(". The path's knots and the times asked for have no gradient")
    return String("")


def _handed(call: RuleCall, mut r: RuleBuild, arguments: String, mut kept: List[Int], mut members: String) raises -> Bool:
    """The node's arguments as the members of a call of its transpose, `kept` the tensors among them. False: a setting is a tensor."""
    var doc = JsonDoc()
    var root = rule_opened(arguments, doc)
    if root < 0:
        return False
    for k in range(json_count(doc, root)):  # small-loop(the node's arguments)
        var name = doc.names[root][k].copy()
        if name == "device" or name == "numeric_mode" or name == "backend":
            continue  # (backend has one word; the device is the program's own word: autograd/function_rule_kit.mojo `RuleProgram.tail`)
        var at = json_item(doc, root, k)
        if json_kind(doc, at) == JSON_OBJECT:
            if json_member(doc, at, "@value") >= 0:
                return False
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
    return True


def _first_shape(call: RuleCall, place: Int, name: String, arguments: String) raises -> List[Int]:
    """The shape of the argument whose gradient the transpose answers first: its tensor's, or, of numbers written in the call itself, that of
    their nested lists."""
    if place >= 0:
        return call.in_shapes[place].dims()
    var doc = JsonDoc()
    var root = rule_opened(arguments, doc)
    var at = json_member(doc, root, name)
    var shape = List[Int]()
    if at >= 0 and json_kind(doc, at) == JSON_OBJECT:
        at = json_member(doc, at, "@array")
    while at >= 0 and json_kind(doc, at) == JSON_ARRAY and json_count(doc, at) > 0:  # small-loop(the axes)
        shape.append(json_count(doc, at))
        at = json_item(doc, at, 0)
    return shape^


def cde_rule(rule: Int, call: RuleCall, mut r: RuleBuild, arguments: String) raises -> Bool:
    """The rule's programs (module note). False: none for these arguments."""
    if call.output != 0:  # (a path's knots)
        return False
    var allowed: List[String]
    var smooth: List[String]  # in the order of the transpose's answers
    var function: String
    var given: String
    if rule == CDE_RULE_CDEINT:
        smooth = [String("z0"), String("args"), String("X")]
        allowed = [String("z0"), String("args"), String("X"), String("t"), String("grid_points")]
        function = String("cde.cdeint_vjp")
        given = String("grad_z")
    elif rule == CDE_RULE_NEURAL:
        smooth = [String("weights"), String("coeffs")]
        allowed = [String("weights"), String("coeffs"), String("t")]
        function = String("cde.neural_cde_predict_vjp")
        given = String("grad_outputs")
    elif rule == CDE_RULE_FIT:
        if call.text("loss", String("mse")) != "mse" and r.wants(call.array("y")):
            return False  # (a class)
        smooth = [String("weights"), String("coeffs"), String("y")]
        allowed = [String("weights"), String("coeffs"), String("y"), String("t")]
        function = String("cde.neural_cde_fit_vjp")
        given = String("grad_weights")
    elif rule == CDE_RULE_HELD:
        smooth = [String("coeffs")]
        allowed = [String("coeffs"), String("t")]
        function = String("")
        given = String("")
    elif rule == CDE_RULE_EVALUATE:
        smooth = [String("X")]
        allowed = [String("X"), String("grid_points"), String("times")]
        function = String("cde.path_evaluate_vjp")
        given = String("grad_values")
    else:
        smooth = [String("x")]
        allowed = [String("x"), String("t")]
        function = String("cde.logsig_windows_vjp") if rule == CDE_RULE_LOGSIG else String("cde.interpolation_coeffs_vjp")
        given = String("grad_logsignatures") if rule == CDE_RULE_LOGSIG else String("grad_coeffs")
    if not rule_named_only(call, allowed):
        return False
    var places = List[Int]()
    var wanted = False
    for k in range(len(smooth)):  # small-loop(the arguments with a gradient)
        places.append(call.array(smooth[k]))
        wanted = wanted or r.wants(places[k])
    if not wanted:
        return True  # (a time alone asks for a gradient: refused by its name)
    if rule == CDE_RULE_HELD:
        r.give(places[0], r.gradient())  # (the same numbers)
        return True
    var kept = List[Int]()
    var members = String("")
    if not _handed(call, r, arguments, kept, members):
        return False
    if rule == CDE_RULE_NATURAL:
        members += "\"interpolation\": \"natural\", "
    elif rule == CDE_RULE_HERMITE:
        members += "\"interpolation\": \"hermite\", "
    elif rule == CDE_RULE_LINEAR:
        members += "\"interpolation\": \"linear\", "
    var path = 1 if rule == CDE_RULE_FIT else len(smooth) - 1
    if (rule == CDE_RULE_CDEINT or rule == CDE_RULE_NEURAL or rule == CDE_RULE_FIT) and not r.wants(places[path]):
        members += "\"with_grad_path\": false, "
    members += rule_mark(given, len(kept))
    kept.append(r.gradient())
    ref p = r.backward
    # (the first answer is z0's or the weights' gradient, which are always given: the shape of that argument)
    var called = p.call(function, kept, members, _first_shape(call, places[0], smooth[0], arguments))
    var bars = List[Int]()
    for k in range(len(smooth)):  # small-loop(as above)
        if not r.wants(places[k]):
            bars.append(-1)
        elif k == 0:
            bars.append(called)
        else:
            bars.append(p.output(called, k, call.in_shapes[places[k]].dims()))
    for k in range(len(smooth)):  # small-loop(as above)
        if bars[k] >= 0:
            r.give(places[k], bars[k])
    if rule == CDE_RULE_CDEINT:
        r.refuse_answer(False, String(_NOT_FINITE))
    return True
