# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RULE OF A DISTRIBUTION'S DENSITY, MASS AND DISTRIBUTION FUNCTIONS (lane w881, 2026-12-25; here since lane w1119, out of
autograd/function_rules_expr.mojo, the statements unchanged): `fn_law_programs`, over a law's row of
metricsfn/rules_laws_table.mojo, whose module note states the mathematics.

WHY IT IS HERE. The expression differentiator (autograd/function_rules_expr.mojo) is compiled into every library that holds a
derivative rule. It knows the FORM `law.function[its arrays](its arguments)`, a call of a distribution's function, and no law:
which arrays a law's function takes is data the formula carries. The laws' own rows are written without them, and `law_named`
writes them in from the table when a row is read, so adding a law changes the table, and the library that answers for the laws
(metricsfn/rule_rows_laws.mojo), alone.

CARE: once per function node, output and set of shapes; the loops are over a law's shapes and a row's bytes. State: none.
Unsafe memory operations: none."""
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_TEXT
from autograd.function_rules_expr import (
    RuleArgs, RuleGraph, rule_argument, rule_build, rule_diff, rule_finish, rule_served_words, rule_value_at, RULE_G_NUMBER,
    _OPS_EXP, _OPS_MUL, _is_digit, _is_letter, _text_member,
)
from autograd.program import OpsProgram
from autograd.rankn import ShapeN
from autograd.rule_text import rule_array_names, rule_cut, rule_row, rule_slice
from metricsfn.rules_laws_table import LAW_RULES, MASS_RULES

# the six functions of a continuous distribution, and the two of a discrete one that have a rule
comptime _LAW_LOGPDF = 0
comptime _LAW_PDF = 1
comptime _LAW_CDF = 2
comptime _LAW_SF = 3
comptime _LAW_LOGCDF = 4
comptime _LAW_LOGSF = 5
comptime _LAW_LOGPMF = 6
comptime _LAW_PMF = 7
#: what a discrete law's line is counted from in `fn_law_rule`
comptime _MASS_LINE = 1000


def _arrays_of(law: String, function: String) raises -> String:
    """The arrays of `law`'s `function`, parted by commas: x (a discrete law's k), then its shapes; the shapes alone for its
    mean, variance and entropy."""
    var row = String("")
    var variable = String("x")
    if rule_row(LAW_RULES, law, row) < 0:
        variable = String("k")
        if rule_row(MASS_RULES, law, row) < 0:
            raise Error("RuntimeError: mojolearn: internal error in a derivative rule: no distribution '" + law + "'")
    var names = rule_array_names(rule_cut(row, ord("|"))[1])
    var text = String("")
    if not (function == "mean" or function == "var" or function == "entropy"):
        text = variable^
    for j in range(len(names)):  # small-loop(the law's shapes: at most four)
        if text.byte_length() > 0:
            text += ","
        text += names[j]
    return text^


def law_named(text: String) raises -> String:
    """`text`, a row or an expression of the laws' tables, with the arrays of every law's function it calls written in:
    `ncf.pdf(X,a,b,c)` is `ncf.pdf[x,dfn,dfd,nc](X,a,b,c)`, as autograd/function_rules_expr.mojo reads a call. Once per row
    read when a rule is bound; a text that calls no law is itself."""
    var view = text.as_bytes()
    var n = len(view)
    var made = String("")
    var start = 0
    var i = 0
    while i < n:  # small-loop(one row's bytes, once per rule bound)
        if _is_digit(Int(view[i])):
            while i < n and (_is_digit(Int(view[i])) or Int(view[i]) == ord(".") or Int(view[i]) == ord("e")):  # small-loop(a number)
                i += 1
            continue
        if not _is_letter(Int(view[i])):
            i += 1
            continue
        var j = i
        var dot = -1
        while j < n and (_is_letter(Int(view[j])) or _is_digit(Int(view[j])) or Int(view[j]) == ord(".")):  # small-loop(a name)
            if Int(view[j]) == ord("."):
                dot = j
            j += 1
        if dot >= 0 and j < n and Int(view[j]) == ord("("):
            made += rule_slice(text, start, j) + "[" + _arrays_of(rule_slice(text, i, dot), rule_slice(text, dot + 1, j)) + "]"
            start = j
        i = j
    if start == 0:
        return text.copy()
    return made + rule_slice(text, start, n)


def _law_form(method: String) -> Int:
    if method == "logpdf":
        return _LAW_LOGPDF
    if method == "pdf":
        return _LAW_PDF
    if method == "cdf":
        return _LAW_CDF
    if method == "sf":
        return _LAW_SF
    if method == "logcdf":
        return _LAW_LOGCDF
    if method == "logsf":
        return _LAW_LOGSF
    if method == "logpmf":
        return _LAW_LOGPMF
    if method == "pmf":
        return _LAW_PMF
    return -1


def fn_law_rule(name: String) raises -> Int:
    """Eight times the line of the law table that holds the distribution of `name` ('stats.gamma.logpdf'; a discrete law's
    line counts from _MASS_LINE) plus which of the eight functions it is, or -1. Once per function node per session."""
    var parts = rule_cut(name, ord("."))
    if len(parts) != 3:
        return -1
    var form = _law_form(parts[2])
    if form < 0:
        return -1
    var row = String("")
    if form >= _LAW_LOGPMF:
        var mass_line = rule_row(MASS_RULES, parts[1], row)
        return 8 * (_MASS_LINE + mass_line) + form if mass_line >= 0 else -1
    var line = rule_row(LAW_RULES, parts[1], row)
    return 8 * line + form if line >= 0 else -1


def fn_law_words(keys: List[String], values: List[SchemaValue]) -> String:
    """A law's own setting for a function of that law a rule calls: levy_stable's `parameterization`, where the node named
    one (lane w915). Nothing for every other law. (The device goes to every call by RuleGraph.tail.)"""
    return _text_member(keys, values, String("parameterization"))


def rule_stable_turn(mut g: RuleGraph, law: String, keys: List[String], values: List[SchemaValue], names: List[String],
                 ids: List[Int]) raises -> Int:
    """What the scale adds to X in d F / d scale = -p (X + it): the number 0, but for levy_stable at alpha = 1 in S1, the
    default, whose variable is moved by 2 beta scale log(scale) / pi too (core/special_tails_eval.mojo `dist_loc`): with
    Z = X - 2 beta log(scale) / pi, dZ / dscale = -(X + 2 beta / pi) / scale (lane w915: it was left out)."""
    if law != "levy_stable":
        return g.number(0.0)
    var k = rule_value_at(keys, String("parameterization"))
    if k >= 0 and values[k].kind == SCHEMA_VALUE_TEXT and values[k].text == "S0":
        return g.number(0.0)
    return rule_build(g, String("where(eq(alpha,1),0.6366197723675814*beta,0)"), names, ids)[0]


def fn_law_programs(name: String, keys: List[String], values: List[SchemaValue], array_keys: List[String],
                    array_inputs: List[Int], in_shapes: List[ShapeN],
                    in_ids: List[Bool], needs: List[Bool], out_shape: ShapeN, mut forward: OpsProgram,
                    mut backward: OpsProgram, mut saved: List[Int]) raises -> Bool:
    """THE ONE RULE of the six functions of every continuous distribution and of the mass of every discrete one
    (metricsfn/rules_laws_table.mojo, the module note). False (the refusal): a density with no closed derivative, a
    shape the row refuses, or a whole number (k and loc of a discrete law)."""
    var parts = rule_cut(name, ord("."))
    var form = _law_form(parts[2])
    var row = String("")
    var mass = form >= _LAW_LOGPMF
    if form < 0 or rule_row(MASS_RULES if mass else LAW_RULES, parts[1], row) < 0:
        return False
    var columns = rule_cut(law_named(row), ord("|"))
    var shapes = rule_array_names(columns[1])
    var marks = rule_cut(columns[1], ord(","))
    var density = form == _LAW_LOGPDF or form == _LAW_PDF or mass
    var logarithm = form == _LAW_LOGPDF or form == _LAW_LOGCDF or form == _LAW_LOGSF or form == _LAW_LOGPMF
    if density and columns[2] == "none":
        return False
    var a = RuleArgs(array_keys, array_inputs, len(in_shapes))
    # (lane w915a: the density and the row's own functions run on the device the node asked for: they were called without
    # it, so a node on device='cpu' of a GPU library had its backward's density on the GPU)
    a.g.tail = _text_member(keys, values, String("device"))
    var variable = String("k") if mass else String("x")
    var x_at = rule_value_at(array_keys, variable)
    var loc_at = rule_value_at(array_keys, String("loc"))
    var scale_at = rule_value_at(array_keys, String("scale"))
    # x (a discrete law's k), loc, scale and the shapes: each a tensor, or a NUMBER of the node's arguments (lane w893: a
    # number was not looked for, so norm.logpdf(x, loc=1.0, scale=2.0) took X = x and scale = 1, a silent wrong gradient)
    var x_id = rule_argument(a, keys, values, array_keys, variable, True, 0.0)
    var loc_id = rule_argument(a, keys, values, array_keys, String("loc"), False, 0.0)
    var scale = rule_argument(a, keys, values, array_keys, String("scale"), False, 1.0)
    if x_id < 0 or loc_id < 0 or scale < 0:
        return False
    # a discrete law (lane w894): k and loc are whole numbers, and it has no scale: no gradient in any of the three
    if mass and ((x_at >= 0 and needs[array_inputs[x_at]]) or (loc_at >= 0 and needs[array_inputs[loc_at]])
                 or (scale_at >= 0 and needs[array_inputs[scale_at]])):
        return False
    # X = (x - loc) / scale
    var standard = a.g.sub(x_id, loc_id)
    standard = a.g.div(standard, scale)
    var folds = a.g.nodes[standard].op == RULE_G_NUMBER
    if a.g.nodes[standard].op == _OPS_MUL:
        folds = a.g.nodes[a.g.nodes[standard].args[0]].op == RULE_G_NUMBER
    if folds:
        # X is a node of its own (its value, by name) where the graph would fold it away. x, loc and scale all numbers:
        # a derivative in X would be one in every equal number. A scale given as a number: X is (1 / scale) (x - loc), a
        # product by a number, and `RuleGraph.mul` makes of c X the one product (c / scale) (x - loc), which is no longer
        # X to `rule_diff`: -0.5 X X lost one of its two factors, half the slope (lane w898, found by tracing
        # norm.logpdf(3, loc=1, scale=2) by hand: ~/mojolearn-evidence/w898/law_trace.txt)
        var value: List[Int] = [standard]
        standard = a.g.named(String("value"), value, standard)
    var names = List[String]()
    var ids = List[Int]()
    names.append(String("X"))
    ids.append(standard)
    # each shape: its argument (-1: a number), whether its row serves it here, and whether its gradient is needed
    var shape_at = List[Int]()
    var served = List[Bool]()
    var asked = List[Bool]()
    var tensors = (1 if x_at >= 0 else 0) + (1 if loc_at >= 0 else 0) + (1 if scale_at >= 0 else 0)
    # what the law's own density is called with (the distribution functions): every tensor, and every number given
    var own_keys = array_keys.copy()
    var given = List[Int]()
    for k in range(len(array_keys)):  # small-loop(the node's array arguments)
        given.append(a.ids[k])
    if x_at < 0:
        own_keys.append(variable.copy())
        given.append(x_id)
    if loc_at < 0 and rule_value_at(keys, String("loc")) >= 0:
        own_keys.append(String("loc"))
        given.append(loc_id)
    if scale_at < 0 and rule_value_at(keys, String("scale")) >= 0:
        own_keys.append(String("scale"))
        given.append(scale)
    for j in range(len(shapes)):  # small-loop(the law's shapes: at most four)
        var k = rule_value_at(array_keys, shapes[j])
        var shape_id = rule_argument(a, keys, values, array_keys, shapes[j], True, 0.0)
        if shape_id < 0:
            return False
        if k >= 0:
            tensors += 1
        else:
            own_keys.append(shapes[j].copy())
            given.append(shape_id)
        shape_at.append(k)
        names.append(shapes[j].copy())
        ids.append(shape_id)
        var refused = marks[j].endswith("--") or (not density and marks[j].endswith("-"))
        served.append(not refused)
        asked.append(k >= 0 and needs[array_inputs[k]])
        if refused and asked[j]:
            return False
    if len(array_keys) != tensors:
        return False
    var lowest = a.g.number(-3.4028234e38)
    var zero = a.g.number(0.0)
    var one = a.g.number(1.0)
    # the row's fifth column: the law has an end, a pole or a corner at X = 0 (the module note of the laws)
    var corner = len(columns) > 4
    var at_corner = a.g.compare(0, standard, zero) if corner else zero
    var d_x: Int
    var outside: Int  # (-1: the derivatives hold everywhere)
    var d_shapes = List[Int](length=len(shapes), fill=zero)
    var d_scale: Int
    if density:
        # the derivatives of log f in X and in each served shape
        var weight = a.incoming if logarithm else a.g.mul(a.incoming, a.answer)
        outside = a.g.compare(4, a.answer, lowest) if logarithm else a.g.compare(0, a.answer, zero)
        if mass:
            names.append(String("R"))
            ids.append(a.answer)
        var slope = zero
        var made = List[Int]()
        var explicit = columns[2].startswith(":")
        if explicit:
            made = rule_build(a.g, rule_slice(columns[2], 1, columns[2].byte_length()), names, ids)
            slope = made[0]
        else:
            made = rule_build(a.g, columns[2], names, ids)
            if not mass:
                slope = rule_diff(a.g, made[0], standard)
        var pulled = a.g.mul(weight, slope)
        d_x = a.g.div(pulled, scale)
        var turned = a.g.mul(standard, pulled)
        var both = a.g.add(weight, turned)
        d_scale = a.g.div(both, scale)
        if corner:
            # 1 + X s, X s having the row's limit at X = 0, where it is 0 times an infinite slope; the density comes last:
            # it may be infinite there too
            var limit = rule_build(a.g, columns[4], names, ids)[0]
            var product = a.g.mul(standard, slope)
            var part = a.g.choose(at_corner, limit, product)
            var whole = a.g.add(one, part)
            var weighed = a.g.mul(weight, whole)
            d_scale = a.g.div(weighed, scale)
        # (the explicit derivatives of a density begin with X's, those of a mass with the first served parameter's)
        var next = 0 if mass else 1
        # the derivatives of the mass itself, where the row gives them: they hold where the mass is 0 too
        var direct = form == _LAW_PMF and columns[3].byte_length() > 0
        if direct:
            made = rule_build(a.g, columns[3], names, ids)
            outside = -1
            weight = a.incoming
        for j in range(len(shapes)):  # small-loop(the law's shapes)
            if not served[j]:
                continue
            var here = next
            next += 1
            if not asked[j]:
                continue
            var d = made[here] if explicit or direct else rule_diff(a.g, made[0], ids[1 + j])
            d_shapes[j] = a.g.mul(weight, d)
    else:
        # the law's own density at the node's own arguments, over the answer for the two logarithms
        var path = String("stats.") + parts[1] + (String(".logpdf") if logarithm else String(".pdf"))
        # (lane w915: levy_stable's own density in the parameterization the node asked for; it was always S1's)
        var own = a.g.call(path, own_keys, given, fn_law_words(keys, values))
        var weight = a.incoming
        if form == _LAW_SF or form == _LAW_LOGSF:
            var minus = a.g.number(-1.0)
            weight = a.g.mul(minus, weight)
        outside = a.g.compare(0, own, zero)
        var ratio = own
        if logarithm:
            # no density, or an answer of -inf (the logarithm of the 0 at the support's own end)
            var no_density = a.g.compare(4, own, lowest)
            var no_answer = a.g.compare(4, a.answer, lowest)
            outside = a.g.choose(no_density, one, no_answer)
            var apart = a.g.sub(own, a.answer)
            ratio = a.g.unary(_OPS_EXP, apart)
        d_x = a.g.mul(weight, ratio)
        var turn = rule_stable_turn(a.g, parts[1], keys, values, names, ids)  # (the number 0 for every other law: no node)
        var moved = a.g.add(standard, turn)
        d_scale = a.g.mul(moved, d_x)
        if corner:
            d_scale = a.g.choose(at_corner, zero, d_scale)
        var wanted = False
        for j in range(len(shapes)):  # small-loop(the law's shapes)
            wanted = wanted or (served[j] and asked[j])
        if wanted:
            # (dF / dshape) / f(X), given ("r:") or as (dt / dshape) / (dt / dX); f(X) is scale times the density
            var ratios = columns[3].startswith("r:")
            var made = rule_build(a.g, rule_slice(columns[3], 2 if ratios else 0, columns[3].byte_length()), names, ids)
            var next = 0
            for j in range(len(shapes)):  # small-loop(the law's shapes)
                if not served[j]:
                    continue
                var here = next
                next += 1
                if not asked[j]:
                    continue
                if ratios:
                    var spread = a.g.mul(scale, made[here])
                    d_shapes[j] = a.g.mul(d_x, spread)
                else:
                    var along = rule_diff(a.g, made[0], ids[1 + j])
                    var across = rule_diff(a.g, made[0], standard)
                    var slope = a.g.div(along, across)
                    var spread = a.g.mul(scale, slope)
                    d_shapes[j] = a.g.mul(d_x, spread)
                if corner:
                    d_shapes[j] = a.g.choose(at_corner, zero, d_shapes[j])
    # outside the support every one of them is 0
    if x_at >= 0 and needs[array_inputs[x_at]]:
        var gradient = a.g.choose(outside, zero, d_x)
        a.give(x_at, gradient)
    var minus = a.g.number(-1.0)
    if loc_at >= 0 and needs[array_inputs[loc_at]]:
        var d = a.g.mul(minus, d_x)
        var gradient = a.g.choose(outside, zero, d)
        a.give(loc_at, gradient)
    if scale_at >= 0 and needs[array_inputs[scale_at]]:
        var d = a.g.mul(minus, d_scale)
        var gradient = a.g.choose(outside, zero, d)
        a.give(scale_at, gradient)
    for j in range(len(shapes)):  # small-loop(the law's shapes)
        if served[j] and asked[j]:
            var gradient = a.g.choose(outside, zero, d_shapes[j]) if outside >= 0 else d_shapes[j]
            a.give(shape_at[j], gradient)
    rule_finish(a.g, a.slots, a.grads, in_shapes, in_ids, out_shape, forward, backward, saved)
    return True


def fn_law_refusal(name: String) raises -> String:
    """What a refusal adds for a density, a mass or a distribution function whose rule serves some of its arguments: which
    (error path only). "" for every other name."""
    if fn_law_rule(name) < 0:
        return String("")
    var parts = rule_cut(name, ord("."))
    var mass = _law_form(parts[2]) >= _LAW_LOGPMF
    var row = String("")
    _ = rule_row(MASS_RULES if mass else LAW_RULES, parts[1], row)
    var columns = rule_cut(row, ord("|"))
    var density = mass or parts[2] == "pdf" or parts[2] == "logpdf"
    if density and columns[2] == "none" and not mass:
        return (String(". The derivative of this distribution's density has no closed form in the library's functions: ")
                + "its rule serves no argument")
    var names = rule_array_names(columns[1])
    var marks = rule_cut(columns[1], ord(","))
    var listed = List[String]()
    if not mass:
        listed.append(String("x"))
        listed.append(String("loc"))
        listed.append(String("scale"))
    for j in range(len(names)):  # small-loop(the law's shapes)
        if not (marks[j].endswith("--") or (not density and marks[j].endswith("-"))):
            listed.append(names[j].copy())
    if len(listed) == 0:
        return (String(". Every argument is a whole number, or one in which the mass has no derivative in closed form in ")
                + "the library's functions: its rule serves no argument")
    if mass:
        return (rule_served_words(listed)
                + " only: the others are whole numbers, or have no closed form in the library's functions")
    return rule_served_words(listed) + " only: the others have no closed form in the library's functions"
