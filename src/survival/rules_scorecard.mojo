# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A SCORECARD'S POINTS AND A COEFFICIENT'S LIMITS AS THEIR OWN FORMULAS (lane w1106g, 2026-12-30; docs/plans/SCIENTIFIC_COMPOSITION.md part
(d), T4; beside the functions' rows since lane w1110d, answered by survival/rule_rows_survival.mojo), over autograd/
function_rule_state.mojo: scorecard_points in the coefficients, logistic_conf_int in the coefficients and their errors.

THE CHECK: where a formula does not give the function's own answer to 0.002 of its size, the backward is refused in words.

CARE: once per node, output and set of shapes; the loop is over a call's arguments. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall, RULE_EQ, RULE_GT, RULE_NE
from autograd.function_rule_rows import _column, _least, _row
from autograd.function_rule_state import RuleStatement, stated_checked
from autograd.function_rule_steps import _counting
from autograd.rule_text import rule_value_text as _value_text
from core.json_schema_value import json_number_value
from core.native_json_value import JsonDoc, JSON_NUMBER, JSON_OBJECT, json_kind, json_member, json_parse

comptime _FAR = 1e30


def scorecard_has(name: String) -> Bool:
    """Whether function `name` has its rule here."""
    return name == "scorecard_points" or name == "logistic_conf_int" or name == "logistic_inference"


def scorecard_words(name: String) -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if name == "logistic_inference":
        return String(". Its rule serves X, of two classes without class_weight and cov_type='nonrobust', with an l2 penalty or none, "
                      + "the fitted coefficients held: the errors, the z "
                      + "statistics, their p-values, the intervals and the covariance")
    if name == "scorecard_points":
        return String(". Its rule serves the points in the coefficients, without rounding; the factor, the offset and the range are "
                      + "read from the points")
    if name == "logistic_conf_int":
        return String(". Its rule serves the arrays whose rows it answers, and the values it is a formula of")
    return String("")


def scorecard_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The function's formula for the output asked for, -1 where these arguments have none here."""
    if call.name == "logistic_inference":
        return _inference(call, s)
    return _points(call, s) if call.name == "scorecard_points" else _limits(call, s)


def scorecard_outputs(call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]) raises:
    """The coefficients beside whose errors logistic_inference's rule is."""
    var x = call.array("X")
    if call.name != "logistic_inference" or x < 0 or call.output < 1 or call.output > 5:
        return
    var d = call.in_shapes[x].d[1] if call.in_shapes[x].ndim == 2 else 1
    var p = call.out_shape.d[0] if call.out_shape.ndim >= 1 else 0
    if p == d or p == d + 1:
        outputs.append(0)
        dims.append([p])
        if call.output != 5:
            outputs.append(5)
            dims.append([p, p])


def _penalty(mut s: RuleStatement, information: Int, covariance: Int, features: Int) raises -> Int:
    """(p, p), held: the l2 penalty of the fit on the coefficients of its `features`, the last ones, read from (H + c D) V = I, H the
    rows' information and V the covariance: c = the features' part of the trace of I - H V over that of V. 0 to rounding without a
    penalty. (Audit w1249a: without it the rule was refused for every fit but penalty=None, the default's among them.)"""
    var p = s.p.dim(information, 0)
    var own = s.p.pattern(p, RULE_EQ)
    if features < p:
        own = s.p.mul(own, s.p.compare(RULE_GT, _row(s, _counting(s.p, p)), s.p.full([1, 1], Float32(0))))
    var rows = s.hold(information)
    var held = s.hold(s.p.reshape(covariance, [p, p]))
    var left = s.p.sum(s.p.mul(own, s.p.sub(s.p.pattern(p, RULE_EQ), s.p.matmul(rows, held))), [0, 1])
    var level = s.p.div(left, s.p.sum(s.p.mul(own, held), [0, 1]))  # (1, 1)
    if p == 1:  # (one number says one thing: not whether a penalty or the classes' weights stand beside the rows)
        s.refuse(s.formula(String("gt(abs(c),0.002*h)"), [String("c"), String("h")], [level, rows]),
                 String("the model has one coefficient and a penalty or class weights, which its one number does not tell apart"))
    return s.hold(s.p.mul(own, level))


def _inference(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The information (Z' W Z + the fit's l2 penalty)^-1 of a logistic fit at its coefficients b, Z the rows behind a column of 1, W =
    p (1 - p), and what is made of its diagonal: the errors e, b / e, their two-sided normal p-values, b -+ z e. (Lane w1249.)"""
    var x = s.arg(String("X"))
    if (x < 0 or len(s.others) != (1 if call.output == 5 else 2) or call.text("cov_type", String("nonrobust")) != "nonrobust"
            or s.wants(String("y"))):
        return -1
    var b = s.p.line(s.others[0])
    var p = s.p.dim(b, 0)
    var n = s.p.dim(x, 0)
    var z = s.p.reshape(x, [n, s.p.shapes[x].count() // n])
    var features = s.p.dim(z, 1)
    if features + 1 == p:
        z = s.p.join([s.p.full([n, 1], Float32(1)), z], 1)
    var chance = s.formula(String("sigmoid(t)"), [String("t")], [s.p.matmul(z, _column(s, b))])
    var weight = s.p.mul(chance, s.p.sub(s.p.full([1, 1], Float32(1)), chance))
    var information = s.p.matmul(s.p.transpose(z), s.p.mul(z, weight))
    var beside = _penalty(s, information, s.answer if call.output == 5 else s.others[1], features)
    var spread = s.call(String("linalg.inv"), [String("a")], [s.p.add(information, beside)], [p, p])
    var made: Int
    if call.output == 5:
        made = spread
    else:
        var errors = s.p.sqrt(s.p.line(s.p.sum(s.p.mul(spread, s.p.pattern(p, RULE_EQ)), [1])))
        if call.output == 1:
            made = errors
        elif call.output == 4:
            var half = s.p.mul(errors, s.special(String("ndtri"), [s.constant(1.0 - 0.5 * call.real("alpha", 0.05))]))
            made = s.p.join([_column(s, s.p.sub(b, half)), _column(s, s.p.add(b, half))], 1)
        else:
            made = s.p.div(b, errors)
            if call.output == 3:
                made = s.p.scale(s.special(String("ndtr"), [s.p.scale(s.p.abs(made), Float32(-1))]), Float32(2))
    if s.p.shapes[made].count() != call.out_shape.count():
        return -1
    stated_checked(s, made, s.answer)
    return made


def _points(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The points of x_prep/scorecard.mojo `sc_points_unit` in the coefficients c: c W by row of the table, W the weights of evidence,
    asked of the function with every coefficient 1; the rows a feature has are asked with every coefficient 0."""
    var c = s.arg(String("coef"))
    var binning = s.arg(String("binning"))
    # (the factor, the offset, the range, and `_points`, whose first rows hold them: read from the points)
    if c < 0 or binning < 0 or call.truth("rounding", False) or call.output != 0:
        return -1
    var d = s.p.shapes[c].count()
    var rows = call.out_shape.d[1]
    var words = String("\"binning\": {\"@input\": 0}, \"coef\": {\"@input\": 1}")
    for k in range(len(call.keys)):  # small-loop(the call's named values)
        if call.keys[k] == "metric_special" or call.keys[k] == "metric_missing":
            var fine = True
            words += String(", \"") + call.keys[k] + "\": " + _value_text(call.values[k], fine)
    var ones = s.p.full([d], Float32(1))
    var none = s.p.full([d], Float32(0))
    var table = s.p.call(call.name, [s.hold(binning), ones], words + ", \"intercept\": 0.0", [d, rows])
    var shown = s.p.call(call.name, [s.hold(binning), none], words + ", \"intercept\": 0.0, \"scaling_method\": \"pdo_odds\"", [d, rows])
    var has = s.p.compare(RULE_NE, shown, s.p.full([1, 1], Float32(0)))
    var each = s.p.mul(s.p.reshape(c, [d, 1]), table)  # (d, rows)
    var at = call.at("intercept")
    var level = 0.0
    if at >= 0:
        level = call.values[at].numbers[0] if len(call.values[at].numbers) > 0 else call.values[at].number
    var method = call.text("scaling_method", String(""))
    var turned = call.truth("reverse_scorecard", False)
    var share = level / Float64(d)
    var scaled = each
    if method == "pdo_odds":
        var factor = _of_dict(call, "pdo", 20.0) / 0.6931471805599453
        var log_odds = s.log(s.constant(_of_dict(call, "odds", 50.0)))
        var names: List[String] = [String("c"), String("f"), String("i"), String("o"), String("p"), String("d"), String("t")]
        scaled = s.formula(String("(p-f*o)/d-f*(t*c+i)"), names,
                           [each, s.constant(factor), s.constant(share), log_odds, s.constant(_of_dict(call, "scorecard_points", 600.0)),
                            s.constant(Float64(d)), s.constant(-1.0 if turned else 1.0)])
    elif method == "min_max":
        var far = s.p.full([1, 1], Float32(_FAR))
        var low = _least(s, s.p.pick(has, each, far), [1])
        var high = s.p.largest(s.p.pick(has, each, s.p.scale(far, Float32(-1))), [1])
        var names: List[String] = [String("c"), String("l"), String("h"), String("i"), String("a"), String("b"), String("d")]
        var given: List[Int] = [each, s.p.sum(low, [0]), s.p.sum(high, [0]), s.constant(level), s.constant(_of_dict(call, "min", 0.0)),
                                s.constant(_of_dict(call, "max", 0.0)), s.constant(Float64(d))]
        var head = String("W=h-l; F=where(gt(W,0),(b-a)/where(gt(W,0),W,1),0); ")
        scaled = s.formula(head + (String("F*(c+i/d)+(a-F*(l+i))/d") if turned else String("(b+F*(l+i))/d-F*(c+i/d)")), names, given)
    elif method.byte_length() > 0:
        return -1
    if call.truth("intercept_based", False):
        scaled = s.p.sub(scaled, _least(s, s.p.pick(has, scaled, s.p.full([1, 1], Float32(_FAR))), [1]))
    var made = s.p.mul(scaled, has)
    stated_checked(s, made, s.answer)
    return made


def _of_dict(call: RuleCall, key: String, default: Float64) raises -> Float64:
    """The number a scaling's settings give `key`: a mapping, read in the node's arguments as they were written. At most three a
    binding."""
    if call.arguments.byte_length() == 0:
        return default
    var doc = JsonDoc()
    var root = json_parse(doc, List[UInt8](call.arguments.as_bytes()))
    var given = json_member(doc, root, "scaling_method_params")
    if given < 0 or json_kind(doc, given) != JSON_OBJECT:
        return default
    var at = json_member(doc, given, key)
    if at < 0 or json_kind(doc, at) != JSON_NUMBER:
        return default
    return json_number_value(doc.text[at].copy())


def _limits(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var params = s.arg(String("params"))
    var errors = s.arg(String("bse"))
    if params < 0 or errors < 0 or call.output != 0 or s.arg(String("alpha")) >= 0 or s.p.shapes[params].count() != s.p.shapes[errors].count():
        return -1
    var reach = s.special(String("ndtri"), [s.constant(1.0 - 0.5 * call.real("alpha", 0.05))])
    var a = params
    var b = errors
    if s.p.rank(params) == 2:  # (a column a class: the classes come first in the answer)
        a = s.p.transpose(params)
        b = s.p.transpose(errors)
    var half = s.p.mul(_column(s, b), reach)
    var middle = _column(s, a)
    var made = s.p.join([s.p.sub(middle, half), s.p.add(middle, half)], 1)
    stated_checked(s, made, s.answer)
    return made
