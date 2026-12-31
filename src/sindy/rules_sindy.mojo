# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRADIENTS OF THE IDENTIFICATION inside a recorded program, with the rows of the family for the rule door (autograd/rule_door.mojo).

ONE CALL EACH, of the function's own product with the node's arguments and the gradient that reached the answer (docs/families/sindy.md
derives them):
  library_transform    library_transform_vjp    the features in x and u
  sparse_regression    sparse_regression_vjp    the coefficients in the features and the targets, the choice of features standing still
  fit_model            fit_model_vjp            the coefficients in x (through the features and through the derivative), x_dot and u
  predict_model        predict_model_vjp        the prediction in x, u and the coefficients
  score_model          score_model_vjp          the score in x, x_dot, u and the coefficients
  differentiate        differentiate(transpose=True): a derivative is linear in x
The backward keeps the tensors the call was given and, of a fit, the coefficients: a fit's rule makes the features and their normal matrix
again and one factor a target, not the fit.

THE COEFFICIENTS A MODEL HOLDS (model_coefficients) are the ones it was given.

A SIMULATION (simulate_model), in x0 and the coefficients. Of a continuous model by the adjoint equations,
  a' = -(df/dx)' a,   q' = -(df/dc)' a,
integrated from each answered time back to the one before by integrate.solve_ivp with the simulation's own integrator and tolerances, the
gradient of a row added to a where it stands (R. Chen et al., Neural ordinary differential equations, 2018): the right-hand side is the
model's program in its adjoint form (usermodel/lower.mojo). It is the derivative of the solution, right to the tolerances. Of a
discrete-time model by predict_model_vjp, a step at a time, exact. A simulation with controls has none here.

CARE: once per node, output and set of shapes; the loops are over a call's arguments, and of a simulation over its times. A call that asks no
gradient pays nothing. State: none. Unsafe memory operations: none."""
from core.native_json_value import JSON_OBJECT, JSON_STRING, JsonDoc, json_count, json_item, json_kind, json_member, json_string, json_write
from autograd.function_rule_kit import RuleBuild, RuleCall, rule_mark
from autograd.rule_door import RuleAsk, RuleMade
from autograd.rule_family import RuleFamily, rule_rows_of
from optimize.rule_arguments import rule_absent, rule_line, rule_numbers, rule_objective, rule_opened, rule_option, rule_truth
from sindy.library import library_expand, pack_op, pack_open, packed_checked
from sindy.program import CONTROL_NONE, model_record, record_text
from sindy.words import LB_POLYNOMIAL, PK_LIBRARY

comptime SINDY_FEATURES_RULE = 22580
comptime SINDY_REGRESSION_RULE = 22581
comptime SINDY_FIT_RULE = 22582
comptime SINDY_PREDICT_RULE = 22583
comptime SINDY_SCORE_RULE = 22584
comptime SINDY_SLOPE_RULE = 22585
comptime SINDY_HELD_RULE = 22586
comptime SINDY_SIMULATE_RULE = 22587
comptime _FEATURES = "sindy.library_transform"
comptime _REGRESSION = "sindy.sparse_regression"
comptime _FIT = "sindy.fit_model"
comptime _PREDICT = "sindy.predict_model"
comptime _SCORE = "sindy.score_model"
comptime _SLOPE = "sindy.differentiate"
comptime _HELD = "sindy.model_coefficients"
comptime _SIMULATE = "sindy.simulate_model"
comptime _NOT_FINITE = "the answer is not finite, and has no derivative there"
comptime _STOPPED = "its derivative is the adjoint equations integrated backward in time, and that integration did not reach the time before: the model is unstable backward in time there; ask more times"
#: integrate.solve_ivp's `y` among its answers
comptime _SOLVED = 1


def _handed(call: RuleCall, mut r: RuleBuild, doc: JsonDoc, root: Int, left: List[String], mut kept: List[Int], mut members: String) raises -> Bool:
    """The node's arguments but `left` as the `members` of a call of the backward's, each tensor kept and named by its place in `kept`. False where
    one is a setting given as a tensor, or a tensor of whole numbers: no rule then."""
    for k in range(json_count(doc, root)):  # small-loop(the node's arguments)
        var name = doc.names[root][k].copy()
        var passed = name == "device" or name == "numeric_mode"  # (the device is the program's own word)
        for e in range(len(left)):  # small-loop(a few names)
            passed = passed or name == left[e]
        if passed:
            continue
        if members.byte_length() > 0:
            members += ", "
        var at = json_item(doc, root, k)
        if json_kind(doc, at) == JSON_OBJECT:
            if json_member(doc, at, "@value") >= 0:
                return False
            if json_member(doc, at, "@input") >= 0:
                var which = call.array(name)
                if which < 0 or call.in_ids[which]:
                    return False
                members += rule_mark(name, len(kept))
                kept.append(r.keep_input(which))
                continue
        var bytes = List[UInt8]()
        json_write(doc, at, bytes)
        members += String("\"") + name + "\": " + String(from_utf8=Span(bytes))
    return True


def sindy_product_rule(call: RuleCall, mut r: RuleBuild, arguments: String, product: String, names: List[String], held: Bool,
                       left: List[String]) raises -> Bool:
    """The answer 0 of a function in the arguments `names`, by its own product, whose answers are their gradients in that order (`held`: it
    takes the answer too, as `coef`). False: none for these arguments."""
    if call.output != 0:
        return False
    var places = List[Int]()
    var some = False
    for k in range(len(names)):  # small-loop(the arguments with a gradient)
        places.append(call.array(names[k]))
        some = some or r.wants(places[k])
    if not some:
        return True  # (another argument alone asks for a gradient: refused by its name)
    if places[0] < 0:
        return False  # (its gradient's shape is not known here: the words say to give it as a tensor)
    var doc = JsonDoc()
    var root = rule_opened(arguments, doc)
    if root < 0:
        return False
    var kept = List[Int]()
    var members = String("")
    if not _handed(call, r, doc, root, left, kept, members):
        return False
    if held:
        members += ", " + rule_mark(String("coef"), len(kept))
        kept.append(r.keep_answer())
    var given = r.gradient()
    members += ", " + rule_mark(String("grad"), len(kept))
    kept.append(given)
    ref p = r.backward
    var called = p.call(product, kept, members, call.in_shapes[places[0]].dims())
    var bars = List[Int]()
    for k in range(len(names)):  # small-loop(as above)
        if not r.wants(places[k]):
            bars.append(-1)
        else:
            bars.append(called if k == 0 else p.output(called, k, call.in_shapes[places[k]].dims()))
    for k in range(len(names)):  # small-loop(as above)
        if bars[k] >= 0:
            r.give(places[k], bars[k])
    r.refuse_answer(False, String(_NOT_FINITE))
    return True


def sindy_slope_rule(call: RuleCall, mut r: RuleBuild, arguments: String) raises -> Bool:
    """differentiate's x_dot in x. False: the smoothed state, and what the transposed product was asked for."""
    if call.output != 0:
        return False
    var x_at = call.array("x")
    if not r.wants(x_at):
        return True
    var doc = JsonDoc()
    var root = rule_opened(arguments, doc)
    if root < 0:
        return False
    var kept = List[Int]()
    var left: List[String] = [String("x"), String("transpose")]
    var members = String("")
    if not _handed(call, r, doc, root, left, kept, members):
        return False
    if members.byte_length() > 0:
        members += ", "
    var given = r.gradient()
    members += rule_mark(String("x"), len(kept)) + ", \"transpose\": " + ("false" if rule_truth(doc, root, "transpose") else "true")
    kept.append(given)
    var called = r.backward.call(String(_SLOPE), kept, members, call.in_shapes[x_at].dims())
    r.give(x_at, called)
    return True


def _library_text(doc: JsonDoc, root: Int, states: Int, features: Int) raises -> String:
    """The model's program as the words of a node, over the call's own library; "" where the library is no array of the call."""
    var words = List[UInt32]()
    if rule_absent(doc, root, "feature_library"):
        words = pack_open(PK_LIBRARY)
        var fields: List[UInt32] = [UInt32(0), UInt32(2), UInt32(1), UInt32(0), UInt32(1)]  # (PolynomialLibrary())
        pack_op(words, LB_POLYNOMIAL, fields)
    else:
        var numbers = List[Float64]()
        if not rule_numbers(doc, root, "feature_library", numbers):
            return String("")
        for k in range(len(numbers)):  # driver-loop: over a library's words
            words.append(UInt32(Int(numbers[k])))
        words = packed_checked(words^, PK_LIBRARY, "mojolearn.sindy.SINDy.simulate: feature_library holds no library")
    var names = List[String]()
    for k in range(states):  # small-loop(the state)
        names.append("x" + String(k))
    var lib = library_expand(words, names, states, 0, "mojolearn.sindy.SINDy.simulate")
    if lib.spatial or len(lib.features) != features:
        return String("")
    return record_text(model_record(lib, List[Float32](), states, CONTROL_NONE))


def sindy_simulate_rule(call: RuleCall, mut r: RuleBuild, arguments: String) raises -> Bool:
    """A simulation in x0 and coef (module note). False: none for these arguments."""
    var x0_at = call.array("x0")
    var coef_at = call.array("coef")
    if call.output != 0 or x0_at < 0 or coef_at < 0 or call.out_shape.ndim != 2:
        return False
    if not (r.wants(x0_at) or r.wants(coef_at)):
        return True
    var doc = JsonDoc()
    var root = rule_opened(arguments, doc)
    if root < 0 or not rule_absent(doc, root, "u"):
        return False
    var m = call.out_shape.d[0]
    var d = call.out_shape.d[1]
    var coef_dims = call.in_shapes[coef_at].dims()
    if len(coef_dims) != 2 or coef_dims[0] != d:
        return False
    var p_count = coef_dims[1]
    var k_total = d * p_count
    var states = r.keep_answer()
    var coef = r.keep_input(coef_at)
    if rule_truth(doc, root, "discrete_time"):
        var kept = List[Int]()
        var left: List[String] = [String("x0"), String("t"), String("u"), String("coef"), String("discrete_time"), String("integrator"), String("rtol"), String("atol"),
                                  String("feature_names")]
        var members = String("")
        if not _handed(call, r, doc, root, left, kept, members) or len(kept) > 0:
            return False
        if members.byte_length() > 0:
            members += ", "
        members += rule_mark(String("x"), 0) + ", " + rule_mark(String("coef"), 1) + ", " + rule_mark(String("grad"), 2)
        var g = r.gradient()
        ref p = r.backward
        var a = p.narrow(g, 0, m - 1, 1)  # (1, d)
        var q = p.full(coef_dims, Float32(0))
        for back in range(m - 1):  # driver-loop: over the steps, the last first (program building, once per binding)
            var s = m - 2 - back
            var called = p.call(String("sindy.predict_model_vjp"), [p.narrow(states, 0, s, 1), coef, a], members, [1, d])
            q = p.add(q, p.output(called, 2, coef_dims))
            a = p.add(called, p.narrow(g, 0, s, 1))
        var x0_bar = p.reshape(a, call.in_shapes[x0_at].dims())
        r.give(x0_at, x0_bar)
        r.give(coef_at, q)
        r.refuse_answer(False, String(_NOT_FINITE))
        return True
    var program = _library_text(doc, root, d, p_count)
    if program.byte_length() == 0:
        return False
    var t_at = call.array("t")
    var numbers = List[Float64]()
    var times: Int
    if t_at >= 0:
        times = r.keep_input(t_at)
    elif rule_numbers(doc, root, "t", numbers) and len(numbers) == m:
        times = -1
    else:
        return False
    var method = String("LSODA")
    if not rule_absent(doc, root, "integrator"):
        var at = json_member(doc, root, "integrator")
        if json_kind(doc, at) != JSON_STRING:
            return False
        method = json_string(doc, at)
    var options = String("")
    if not rule_option(doc, root, "rtol", options) or not rule_option(doc, root, "atol", options):
        return False
    if options.find("\"rtol\"") < 0:
        options += ", \"rtol\": 1.2e-05"
    if options.find("\"atol\"") < 0:
        options += ", \"atol\": 1e-06"
    var members = (String("\"fun\": ") + rule_objective("adjoint", program) + ", " + rule_mark(String("t_span"), 0) + ", " + rule_mark(String("y0"), 1)
                   + ", " + rule_mark(String("t_eval"), 2) + ", " + rule_mark(String("args"), 3) + ", \"method\": \"" + method + "\"" + options)
    r.failed = String(_STOPPED)
    var g = r.gradient()
    ref p = r.backward
    if times < 0:
        times = rule_line(p, numbers)
    else:
        times = p.line(times)
    var theta = p.line(coef)
    var big = 2 * d + k_total
    var a = p.reshape(p.narrow(g, 0, m - 1, 1), [d])
    var q = p.full([k_total], Float32(0))
    for back in range(m - 1):  # driver-loop: over the intervals, the last first (program building, once per binding)
        var i = m - 1 - back
        var before = p.narrow(times, 0, i - 1, 1)
        var span = p.join([p.narrow(times, 0, i, 1), before], 0)
        var z = p.join([p.reshape(p.narrow(states, 0, i, 1), [d]), a, q], 0)
        var called = p.call(String("integrate.solve_ivp"), [span, z, before, theta], members, [1])
        var flat = p.reshape(p.output(called, _SOLVED, [big, 1]), [big])
        a = p.add(p.narrow(flat, 0, d, d), p.reshape(p.narrow(g, 0, i - 1, 1), [d]))
        q = p.narrow(flat, 0, 2 * d, k_total)
    var x0_bar = p.reshape(a, call.in_shapes[x0_at].dims())
    var coef_bar = p.reshape(q, coef_dims)
    r.give(x0_at, x0_bar)
    r.give(coef_at, coef_bar)
    r.refuse_answer(False, String(_NOT_FINITE))
    return True


struct SindyRules(RuleFamily):
    @staticmethod
    def find(name: String) raises -> Int:
        if name == _FEATURES:
            return SINDY_FEATURES_RULE
        if name == _REGRESSION:
            return SINDY_REGRESSION_RULE
        if name == _FIT:
            return SINDY_FIT_RULE
        if name == _PREDICT:
            return SINDY_PREDICT_RULE
        if name == _SCORE:
            return SINDY_SCORE_RULE
        if name == _SLOPE:
            return SINDY_SLOPE_RULE
        if name == _HELD:
            return SINDY_HELD_RULE
        return SINDY_SIMULATE_RULE if name == _SIMULATE else -1

    @staticmethod
    def holds(rule: Int) -> Bool:
        return rule >= SINDY_FEATURES_RULE and rule <= SINDY_SIMULATE_RULE

    @staticmethod
    def words(name: String) raises -> String:
        if name == _FEATURES:
            return String(". Its rule serves x and u, x given as a tensor; a library is whole-number words")
        if name == _REGRESSION:
            return String(". Its rule serves the answer coef in theta and y, theta given as a tensor, where the choice of features stands still; "
                          + "initial_guess chooses and has no gradient")
        if name == _FIT:
            return String(". Its rule serves the answer coef in x, x_dot and u, x given as a tensor, where the choice of features stands still; t, "
                          + "initial_guess and the settings have no gradient")
        if name == _PREDICT:
            return String(". Its rule serves x, u and coef, x given as a tensor")
        if name == _SCORE:
            return String(". Its rule serves x, x_dot, u and coef, x given as a tensor; t has no gradient")
        if name == _SLOPE:
            return String(". Its rule serves the answer x_dot in x; the times t have no gradient")
        if name == _HELD:
            return String(". Its rule serves coef")
        if name == _SIMULATE:
            return String(". Its rule serves x0 and coef, both tensors, of a model without controls; t has no gradient. A simulation under controls is "
                          + "integrate.solve_ivp of to_program's program, whose args have one")
        if name.startswith("sindy.") and name.endswith("_vjp"):
            return String(". It is itself a gradient, and a second derivative is not offered")
        if name == "sindy.model_program":
            return String(". Its answer is a program's words: with coefficients_as_args=True the coefficients are an input of the program, and every "
                          + "solver that takes it differentiates in them")
        if name.startswith("sindy."):
            return String(". Its answer is text, or whole-number words")
        return String("")

    @staticmethod
    def written(rule: Int, call: RuleCall, mut r: RuleBuild, arguments: String, extent: Int) raises -> Bool:
        var none = List[String]()
        if rule == SINDY_FEATURES_RULE:
            return sindy_product_rule(call, r, arguments, String("sindy.library_transform_vjp"), [String("x"), String("u")], False, none)
        if rule == SINDY_REGRESSION_RULE:
            return sindy_product_rule(call, r, arguments, String("sindy.sparse_regression_vjp"), [String("theta"), String("y")], True,
                                      [String("initial_guess")])
        if rule == SINDY_FIT_RULE:
            return sindy_product_rule(call, r, arguments, String("sindy.fit_model_vjp"), [String("x"), String("x_dot"), String("u")], True,
                                      [String("initial_guess")])
        if rule == SINDY_PREDICT_RULE:
            return sindy_product_rule(call, r, arguments, String("sindy.predict_model_vjp"), [String("x"), String("u"), String("coef")], False, none)
        if rule == SINDY_SCORE_RULE:
            return sindy_product_rule(call, r, arguments, String("sindy.score_model_vjp"), [String("x"), String("x_dot"), String("u"), String("coef")],
                                      False, none)
        if rule == SINDY_SLOPE_RULE:
            return sindy_slope_rule(call, r, arguments)
        if rule == SINDY_HELD_RULE:
            var at = call.array("coef")
            if call.output != 0 or at < 0:
                return False
            if r.wants(at):
                var g = r.gradient()
                r.give(at, r.backward.reshape(g, call.in_shapes[at].dims()))
            return True
        return sindy_simulate_rule(call, r, arguments)


def rule_rows_sindy(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the identification's rules to one question of the rule door (module note)."""
    return rule_rows_of[SindyRules](operation, ask, made)
