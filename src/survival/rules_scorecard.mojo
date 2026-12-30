# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A SCORECARD'S POINTS AND A COEFFICIENT'S LIMITS AS THEIR OWN FORMULAS (lane w1106g, 2026-12-30; docs/plans/SCIENTIFIC_COMPOSITION.md part
(d), T4; beside the functions' rows since lane w1110d, answered by survival/rule_rows_survival.mojo), over autograd/
function_rule_state.mojo: scorecard_points in the coefficients, logistic_conf_int in the coefficients and their errors.

THE CHECK: where a formula does not give the function's own answer to 0.002 of its size, the backward is refused in words.

CARE: once per node, output and set of shapes; the loop is over a call's arguments. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall, RULE_NE
from autograd.function_rule_rows import _column, _least
from autograd.function_rule_state import RuleStatement, stated_checked
from autograd.rule_text import rule_value_text as _value_text
from core.json_schema_value import json_number_value
from core.native_json_value import JsonDoc, JSON_NUMBER, JSON_OBJECT, json_kind, json_member, json_parse

comptime _FAR = 1e30


def scorecard_has(name: String) -> Bool:
    """Whether function `name` has its rule here."""
    return name == "scorecard_points" or name == "logistic_conf_int"


def scorecard_words(name: String) -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if name == "logistic_inference":
        return String(". It reads a fitted estimator given as a value: logistic_conf_int has a rule in the coefficients and their errors")
    if name == "scorecard_points":
        return String(". Its rule serves the coefficients, without rounding")
    if name == "logistic_conf_int":
        return String(". Its rule serves the arrays whose rows it answers, and the values it is a formula of")
    return String("")


def scorecard_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The function's formula for the output asked for, -1 where these arguments have none here."""
    return _points(call, s) if call.name == "scorecard_points" else _limits(call, s)


def _points(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The points of x_prep/scorecard.mojo `sc_points_unit` in the coefficients c: c W by row of the table, W the weights of evidence,
    asked of the function with every coefficient 1; the rows a feature has are asked with every coefficient 0."""
    var c = s.arg(String("coef"))
    var binning = s.arg(String("binning"))
    if c < 0 or binning < 0 or call.truth("rounding", False) or call.output > 7 or call.output == 6:
        return -1
    var d = s.p.shapes[c].count()
    var rows = s.p.dim(binning, 0)
    var words = String("\"binning\": {\"@input\": 0}, \"coef\": {\"@input\": 1}")
    for k in range(len(call.keys)):  # small-loop(the call's named values)
        if call.keys[k] == "metric_special" or call.keys[k] == "metric_missing":
            var fine = True
            words += String(", \"") + call.keys[k] + "\": " + _value_text(call.values[k], fine)
    if call.output == 0:
        rows = call.out_shape.d[1]
    elif call.output == 7:
        rows = call.out_shape.d[0] - 6
    else:
        return -1  # (the factor, the offset and the range: read them from the points)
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
    if call.output == 7:
        made = s.p.pad(s.p.transpose(made), 0, 6, 0)
        var body = s.p.narrow(made, 0, 6, rows)
        stated_checked(s, body, s.p.narrow(s.p.reshape(s.answer, [rows + 6, d]), 0, 6, rows))
        return made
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
