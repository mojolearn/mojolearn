# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A SCORECARD'S POINTS AND A COEFFICIENT'S LIMITS AS THEIR OWN FORMULAS (lane w1106g, 2026-12-30; docs/plans/SCIENTIFIC_COMPOSITION.md part
(d), T4; beside the functions' rows since lane w1110d, answered by survival/rule_rows_survival.mojo), over autograd/
function_rule_state.mojo: scorecard_points in the coefficients, logistic_conf_int in the coefficients and their errors, woe_transform in
the binning's numbers, scorecard_score in the points.

THE CHECK: where a formula does not give the function's own answer to 0.002 of its size, the backward is refused in words.

CARE: once per node, output and set of shapes; the loop is over a call's arguments. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall, RULE_EQ, RULE_GT, RULE_NE
from autograd.function_rule_rows import _column, _least, _row
from autograd.function_rule_state import RuleStatement, stated_checked
from autograd.function_rule_steps import _counting, _index, _spread
from autograd.rule_text import rule_value_text as _value_text
from core.json_schema_value import json_number_value
from core.native_json_value import JsonDoc, JSON_NUMBER, JSON_OBJECT, json_kind, json_member, json_parse

comptime _FAR = 1e30


def scorecard_has(name: String) -> Bool:
    """Whether function `name` has its rule here."""
    return (name == "scorecard_points" or name == "logistic_conf_int" or name == "woe_transform" or name == "scorecard_score"
            or name == "logistic_inference")


def scorecard_words(name: String) -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if name == "logistic_inference":
        return String(". Its rule serves X, of two classes without class_weight and cov_type='nonrobust', with an l2 penalty or none, "
                      + "the fitted coefficients held: the errors, the z "
                      + "statistics, their p-values, the intervals and the covariance")
    if name == "scorecard_points":
        return String(". Its rule serves the points in the coefficients, without rounding; the factor, the offset and the range are "
                      + "read from the points")
    if name == "woe_transform":
        return String(". Its rule serves binning, whose weight of evidence or event rate of a value's bin it answers; which bin a value is "
                      + "in is a decision")
    if name == "scorecard_score":
        return String(". Its rule serves points, the words scorecard_points answers; which bin a value is in is a decision")
    if name == "logistic_conf_int":
        return String(". Its rule serves the arrays whose rows it answers, and the values it is a formula of")
    return String("")


def scorecard_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The function's formula for the output asked for, -1 where these arguments have none here."""
    if call.name == "woe_transform" or call.name == "scorecard_score":
        return _of_bins(call, s)
    if call.name == "logistic_inference":
        return _inference(call, s)
    return _points(call, s) if call.name == "scorecard_points" else _limits(call, s)


def _of_bins(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """What a table holds for the bin each value is in, the bins asked of woe_transform (metric='indices'). woe_transform reads the
    binning's own column (survival/scorecard_fn_entry.mojo `_bin_read`: 5 words, the special codes, 8 whole numbers and 3 a row of the
    table, then 4 numbers, the splits and 4 a row: event rate, weight of evidence, ..); a score adds the points of a row's bins
    (scorecard_points' words: 6 numbers, the sixth the intercept's, then the points of each row of the table)."""
    var x = s.arg(String("X"))
    var binning = s.arg(String("binning"))
    if x < 0 or binning < 0 or call.output != 0 or s.p.rank(binning) != 2 or s.p.rank(x) < 1 or s.p.rank(x) > 2:
        return -1
    var d = s.p.dim(binning, 1)
    var n = s.p.dim(x, 0)
    if s.p.shapes[x].count() != n * d:
        return -1
    var dims = s.p.dims(x)
    var asked = s.p.call(String("woe_transform"), [s.hold(x), s.hold(binning)],
                         String("\"X\": {\"@input\": 0}, \"binning\": {\"@input\": 1}, \"metric\": \"indices\""), dims)
    var bins = s.p.reshape(s.p.values(s.p.output(asked, 1, dims), True), [n, d])  # -1: a category that was not in the fit
    var most = s.p.reshape(s.hold(s.p.narrow(s.p.narrow(binning, 0, 1, 1), 1, 0, 1)), [1, 1])
    var feature = _spread(s.p, s.p.reshape(_counting(s.p, d), [1, d]), [n, d])
    var names: List[String] = [String("r"), String("b"), String("s")]
    var made: Int
    if call.name == "scorecard_score":
        var points = s.arg(String("points"))
        if points < 0 or s.p.rank(points) != 2 or s.p.dim(points, 1) != d:
            return -1
        # (a category that was not in the fit takes the missing values' row)
        var row = s.hold(s.formula(String("6+where(lt(r,0),b+1,r)+0*s"), names, [bins, most, most]))
        var each = _index(s.p, points, [row, feature], [n, d])
        var level = s.p.reshape(s.p.narrow(s.p.narrow(points, 0, 5, 1), 1, 0, 1), [1, 1])
        made = s.p.add(s.p.sum(each, [1]), level)
    else:
        var word = call.text("metric", String("woe"))
        if word != "woe" and word != "event_rate":
            return -1
        var codes = s.p.reshape(s.hold(s.p.narrow(s.p.narrow(binning, 0, 2, 1), 1, 0, 1)), [1, 1])
        # the first of the table's numbers, and the cell of a bin's; an unknown category's own number is the fourth of the first
        var first = String("P=5+where(gt(s,0),s,1)+8+3*(b+3); ")
        var cell = String("P+4+b+4*where(lt(r,0),0,r)+") + ("1" if word == "woe" else "0")
        var row = s.hold(s.formula(first + "where(lt(r,0),P+3," + cell + ")", names, [bins, most, codes]))
        var each = _index(s.p, binning, [row, feature], [n, d])
        # the special and the missing values' bins answer a number of the call, and so does an unknown category without one of its own
        var given = s.hold(s.formula(first + "P+2+0*r", names, [bins, most, codes]))
        var told = s.hold(_index(s.p, binning, [given, feature], [n, d]))
        var fixed = s.p.full([1, 1], Float32(0))
        if call.text("metric_special", String("")) != "empirical":
            fixed = s.formula(String("eq(r,b)+0*s"), names, [bins, most, most])
        if call.text("metric_missing", String("")) != "empirical":
            fixed = s.p.add(fixed, s.formula(String("eq(r,b+1)+0*s"), names, [bins, most, most]))
        if word == "woe":
            fixed = s.p.add(fixed, s.formula(String("lt(r,0)*eq(s,0)+0*b"), names, [bins, most, told]))
        made = s.p.pick(s.hold(fixed), s.p.reshape(s.answer, [n, d]), each)
    made = s.p.line(made)
    stated_checked(s, made, s.answer)
    return made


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
    # (output 7 is `_points`, the words scorecard_score reads: 6 rows of numbers, then the points by row of the table. The factor, the
    # offset and the range alone: read from those rows)
    var whole = call.output == 7
    if c < 0 or binning < 0 or call.truth("rounding", False) or (call.output != 0 and not whole) or call.out_shape.ndim != 2:
        return -1
    var d = s.p.shapes[c].count()
    var rows = call.out_shape.d[0] - 6 if whole else call.out_shape.d[1]
    if rows < 1:
        return -1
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
    var lowest = -1
    if call.truth("intercept_based", False):
        lowest = _least(s, s.p.pick(has, scaled, s.p.full([1, 1], Float32(_FAR))), [1])
        scaled = s.p.sub(scaled, lowest)
    var made = s.p.mul(scaled, has)
    if whole:
        # the numbers of `sc_points_scale_unit`, a row each: the factor, the offset, the model's least and greatest log odds, and the
        # intercept's points, the sum of the features' lowest
        var away = s.p.full([1, 1], Float32(_FAR))
        var least = s.p.sum(_least(s, s.p.pick(has, each, away), [1]), [0])
        var most = s.p.sum(s.p.largest(s.p.pick(has, each, s.p.scale(away, Float32(-1))), [1]), [0])
        var base = s.p.full([1, 1], Float32(level))
        var low_odds = s.p.add(least, base)
        var high_odds = s.p.add(most, base)
        var factor = s.p.full([1, 1], Float32(1))
        var offset = s.p.full([1, 1], Float32(0))
        if method == "pdo_odds":
            var slope = _of_dict(call, "pdo", 20.0) / 0.6931471805599453
            factor = s.p.full([1, 1], Float32(slope))
            offset = s.formula(String("p-f*log(o)"), [String("p"), String("f"), String("o")],
                               [s.constant(_of_dict(call, "scorecard_points", 600.0)), s.constant(slope),
                                s.constant(_of_dict(call, "odds", 50.0))])
        elif method == "min_max":
            var names: List[String] = [String("l"), String("h"), String("a"), String("b")]
            var given: List[Int] = [low_odds, high_odds, s.constant(_of_dict(call, "min", 0.0)), s.constant(_of_dict(call, "max", 0.0))]
            var head = String("W=h-l; F=where(gt(W,0),(b-a)/where(gt(W,0),W,1),0); ")
            factor = s.formula(head + "F", names, given)
            offset = s.formula(head + ("a-F*l" if turned else "b+F*l"), names, given)
        var own = s.p.sum(lowest, [0]) if lowest >= 0 else s.p.full([1, 1], Float32(0))
        var tag = s.p.narrow(s.p.reshape(s.answer, call.out_shape.dims()), 0, 0, 1)
        var column = s.p.join([s.p.reshape(factor, [1, 1]), s.p.reshape(offset, [1, 1]), low_odds, high_odds, own], 0)
        made = s.p.join([tag, _spread(s.p, column, [5, d]), s.p.transpose(made)], 0)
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
