# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE PREPROCESSING CLASSES' MAPS (lane w887, 2026-12-25, and lane w1106; docs/plans/SCIENTIFIC_COMPOSITION.md part (f); beside the
classes since lane w1110e, answered by x_prep/rule_rows_transformers.mojo): the gradient in X of a method of a fitted state. G is the
gradient of the answer Y.

  curve      Y elementwise in X, or a row over its norm or total: one line of calculus each (`curve_rule`): log1p, asinh, the power
             transforms, the row norms (autograd/function_rule_scaled.mojo), the total counts
  polynomial Y_j = a product of at most `degree` columns: the sum over its factors of G times the other factors
  splines    Y = B-spline bases of each column: the derivative of a basis from the two bases of one degree less
  statements of the form `stated` (`transformer_state`):
    sinh       ArcsinhTransformer.inverse_transform: c sinh(x)
    unpowered  PowerTransformer.inverse_transform: one over the slope of the transform at the answer
    named      FunctionTransformer: the function its construction names (one of the special table, or a session's operation)
    robust     RobustScaler.fit_transform: x_prep/rules_columns.mojo's formula of preprocessing.robust_scale

CARE: built once per binding; nothing here runs per call but the attribute reads, when a recorded call of the method runs. State:
none. Unsafe memory operations: none."""
from checks.numerics import identical_log64  # host numbers that enter the gradient's bits: the owned float64 functions
from core.member_schema_types import SCHEMA_VALUE_ARRAY, SCHEMA_VALUE_NUMBERS
from autograd.function_rule_kit import (
    RuleBuild, RuleCall, RuleProgram, RULE_EQ, RULE_GE, RULE_GT, RULE_LE, RULE_LT, RULE_NE,
)
from autograd.function_rule_scaled import scaled_by_rows
from autograd.function_rule_state import RuleStatement
from autograd.function_rules_special import SPECIAL_RULES
from autograd.member_rule_kit import (
    member_items, member_keep, member_kept, member_read, member_whole, MR_EXP, MR_FLOOR, MR_LOG,
)
from autograd.rule_text import rule_array_names, rule_cut, rule_row
from x_prep.rules_columns import tables_robust


# ------------------------------------------------------------------ elementwise maps and rows over their totals


def curve_rule(call: RuleCall, mut r: RuleBuild, x: Int, state: Int, what: String, d: Int, c: Int) raises -> Bool:
    """The map `what` of a matrix whose answer has its shape."""
    if call.out_shape.ndim != 2 or c != d:
        return False
    if what == "power":
        return _power(call, r, x, state, d)
    if what == "norm":
        return scaled_by_rows(call, r, x)
    if what == "total":
        return _total(call, r, x, state, d)
    var given = r.keep_input(x)
    var g = r.gradient()
    ref p = r.backward
    if what == "log1p":
        var one = p.number(given, Float32(1))
        var up = p.add(given, one)
        var back = p.div(g, up)
        if call.at("base") >= 0:
            back = p.scale(back, Float32(1.0 / identical_log64(call.real("base", 2.0))))
        r.give(x, back)
        # (asked of x, not of the answer: a missing value answers NaN and its own gradient is NaN, as PowerTransformer's; it
        # refuses no other row)
        var least = r.guard.number(x, Float32(-1))
        var flag = r.guard.compare(RULE_LE, x, least)
        r.refuse_if(flag, String("the logarithm of a value plus one that is not positive has no derivative"))
        return True
    if what == "asinh":
        var cofactor = call.real("cofactor", 5.0)
        var square = p.mul(given, given)
        var by = p.number(square, Float32(cofactor * cofactor))
        var both = p.add(square, by)
        var root = p.sqrt(both)
        var back = p.div(g, root)
        r.give(x, back)
        return True
    return False


def _total(call: RuleCall, mut r: RuleBuild, x: Int, state: Int, d: Int) raises -> Bool:
    if call.truth("exclude_highly_expressed", False):
        return False  # (which columns count depends on the values: a step)
    var total = member_keep(r, call, state, String("target_sum_"), [1, 1])
    var left_out = member_keep(r, call, state, String("excluded_"), [1, d])
    var given = r.keep_input(x)
    var y = r.keep_answer()
    var g = r.gradient()
    ref p = r.backward
    var one = p.number(left_out, Float32(1))
    var counted = p.sub(one, left_out)
    var parts = p.mul(given, counted)
    var sums = p.sum(parts, [1])
    var straight = p.mul(g, total)
    var weighted = p.mul(g, y)
    var along = p.sum(weighted, [1])
    var shared = p.mul(along, counted)
    var apart = p.sub(straight, shared)
    var back = p.div(apart, sums)
    r.give(x, back)
    var given_out = member_read(r.guard, call, state, String("excluded_"), [1, d])
    var unit = r.guard.number(given_out, Float32(1))
    var mask = r.guard.sub(unit, given_out)
    var kept = r.guard.mul(x, mask)
    var rows = r.guard.sum(kept, [1])
    var none = r.guard.number(rows, Float32(0))
    var flag = r.guard.compare(RULE_EQ, rows, none)
    r.refuse_if(flag, String("a row whose total is 0 is not scaled by it"))
    return True


def _power(call: RuleCall, mut r: RuleBuild, x: Int, state: Int, d: Int) raises -> Bool:
    """Yeo-Johnson: dy/dx = (|x| + 1)^(sign(x) (l - 1)); Box-Cox: x^(l - 1); then over the deviation. A `fast` GPU fit
    may hold anchors (x_prep/pt_center.mojo `center_apply`): a column of one sign is then answered as (g(x) - g(anchor)) /
    t^a, and its deviation is that one's, so the slope is over t^a too: t = |anchor| + 1 (Box-Cox: the anchor), a = l where
    the anchor's kind is above 0, 2 - l below it, and no anchor where it is 0. A missing value's own gradient is NaN."""
    var box = call.text("method", String("yeo-johnson")) == "box-cox"
    var anchored = call.whole("#anchor_", 0) == d
    var exponents = member_keep(r, call, state, String("lambdas_"), [1, d])
    var anchors = -1
    var kinds = -1
    if anchored:
        anchors = member_keep(r, call, state, String("anchor_"), [1, d])
        kinds = member_keep(r, call, state, String("anchor_kind_"), [1, d])
    var spread = -1
    if call.truth("standardize", True):
        spread = member_keep(r, call, state, String("scaler_scale_"), [1, d])
    var given = r.keep_input(x)
    var g = r.gradient()
    ref p = r.backward
    var one = p.number(exponents, Float32(1))
    var less = p.sub(exponents, one)
    var logs: Int
    if box:
        logs = p._unary(MR_LOG, given)
    else:
        var size = p.abs(given)
        var up = p.add(size, one)
        var log_up = p._unary(MR_LOG, up)
        var side = p.sign(given)
        logs = p.mul(log_up, side)
    var power = p.mul(logs, less)
    if anchored:
        # (the two exponents summed first: each factor alone may leave float32)
        var none = p.number(kinds, Float32(0))
        var up_side = p.compare(RULE_GT, kinds, none)
        var held = p.compare(RULE_NE, kinds, none)
        var two = p.number(exponents, Float32(2))
        var mirrored = p.sub(two, exponents)
        var a = p.pick(up_side, exponents, mirrored)
        var far = p.abs(anchors)
        var base = far if box else p.add(far, one)
        var safe = p.pick(held, base, one)  # (no anchor: t = 1, whose logarithm is 0)
        var log_t = p._unary(MR_LOG, safe)
        var shift = p.mul(a, log_t)
        power = p.sub(power, shift)
    var slope = p._unary(MR_EXP, power)
    var back = p.mul(g, slope)
    if spread >= 0:
        back = p.div(back, spread)
    r.give(x, back)
    return True


# ------------------------------------------------------------------ features


def polynomial_rule(call: RuleCall, mut r: RuleBuild, x: Int, state: Int, d: Int, c: Int) raises -> Bool:
    """Feature j is the product of its factors, a column repeated as its power says, and 1 for the rest. S_t[j, i] is 1 where
    factor t of feature j is column i, read off powers_ by its running sums; Z_t = X S_t^T + (1 where there is no factor
    t); dX = sum_t (G times the other factors) S_t."""
    var degree = call.whole("degree", 2)
    var at = call.at("degree")
    if at >= 0 and (call.values[at].kind == SCHEMA_VALUE_NUMBERS or call.values[at].kind == SCHEMA_VALUE_ARRAY):
        if len(call.values[at].numbers) != 2:
            return False
        degree = Int(call.values[at].numbers[1])
    if degree < 1 or call.out_shape.ndim != 2:
        return False
    var whole = member_whole(r.forward, call, state, String("powers_"), [c, d])
    var held = member_kept(r, whole)
    var given = r.keep_input(x)
    var g = r.gradient()
    ref p = r.backward
    var upper = p.pattern(d, RULE_LE)
    var sums = p.matmul(held, upper)
    var before = p.sub(sums, held)
    var total = p.narrow(sums, 1, d - 1, 1)
    var places = List[Int]()
    var factors = List[Int]()
    for t in range(1, degree + 1):  # small-loop(a feature's factors: the degree)
        var mark = p.number(sums, Float32(t) - Float32(0.5))
        var reached = p.compare(RULE_GT, sums, mark)
        var early = p.compare(RULE_LT, before, mark)
        var place = p.mul(reached, early)
        var absent = p.compare(RULE_LT, total, mark)
        var turned = p.transpose(place)
        var values = p.matmul(given, turned)
        var ones = p.transpose(absent)
        places.append(place)
        factors.append(p.add(values, ones))
    var back = -1
    for t in range(degree):  # small-loop(as above)
        var weight = g
        for s in range(degree):  # small-loop(as above)
            if s != t:
                weight = p.mul(weight, factors[s])
        var part = p.matmul(weight, places[t])
        back = part if back < 0 else p.add(back, part)
    r.give(x, back)
    return True


def splines_rule(call: RuleCall, mut r: RuleBuild, x: Int, state: Int, n: Int, d: Int, c: Int) raises -> Bool:
    """Cox and de Boor: the bases of one degree less at x, then B' = p (B_i / (t_{i+p} - t_i) - B_{i+1} / (t_{i+p+1} -
    t_{i+1})). Outside the base interval "constant" answers constants (slope 0), "linear" goes on with the slope at the
    end, "continue" with the last polynomial; "periodic" wraps x into the interval and adds the last p bases to the first
    p. A knot span of length 0 takes 0 / 0 as 0, de Boor's convention and the class's (x_prep/spline.mojo `_bsplvb`)."""
    var degree = call.whole("degree", 3)
    var outside = call.text("extrapolation", String("constant"))
    var knots = call.whole("#bsplines_", 0)
    var missing = call.text("handle_missing", String("error")) == "zeros"
    if degree < 1 or knots < 2 * degree + 2 or call.out_shape.ndim != 2:
        return False
    var bases = knots - degree - 1
    var periodic = outside == "periodic"
    var splines = bases - degree if periodic else bases
    var kept = splines if call.truth("include_bias", True) else splines - 1
    if c != d * kept:
        return False
    var lines = List[List[Int]]()
    for _ in range(d):  # small-loop(the columns)
        lines.append([1, knots])
    var items = member_items(r.forward, call, state, String("bsplines_"), lines)
    var joined = r.forward.join(items, 0)
    var held = member_kept(r, joined)
    var given = r.keep_input(x)
    var g = r.gradient()
    ref p = r.backward
    var t = p.reshape(held, [1, d, knots])
    var low = p.narrow(t, 2, degree, 1)
    var high = p.narrow(t, 2, knots - degree - 1, 1)
    var v = p.reshape(given, [n, d, 1])
    var there = -1
    if missing:  # (a missing value's features are zeros: a constant)
        there = p.compare(RULE_EQ, v, v)
        v = p.pick(there, v, low)
    if periodic:
        var period = p.sub(high, low)
        var from_low = p.sub(v, low)
        var turns = _over_span(p, from_low, period)
        var whole = p._unary(MR_FLOOR, turns)
        var gone = p.mul(whole, period)
        var left_over = p.sub(from_low, gone)
        v = p.add(low, left_over)
    var below = p.compare(RULE_LT, v, low)
    var above = p.compare(RULE_GT, v, high)
    var floor = p.pick(below, low, v)
    var inside = p.pick(above, high, floor)
    var at = v if outside == "continue" else inside
    # degree 0: the interval that holds x, the last one closed on the right
    var starts = p.narrow(t, 2, 0, knots - 1)
    var ends = p.narrow(t, 2, 1, knots - 1)
    var from_start = p.compare(RULE_GE, inside, starts)
    var to_end = p.compare(RULE_LT, inside, ends)
    var open = p.mul(from_start, to_end)
    var is_last = p.compare(RULE_GE, starts, high)
    var under = p.compare(RULE_LT, starts, high)
    var closes = p.compare(RULE_EQ, ends, high)
    var on_end = p.compare(RULE_GE, inside, high)
    var last = p.mul(closes, on_end)
    var last_one = p.mul(last, under)
    var early = p.number(is_last, Float32(1))
    var before = p.sub(early, is_last)
    var open_in = p.mul(open, before)
    var b = p.add(open_in, last_one)
    var width = knots - 1
    for q in range(1, degree):  # small-loop(the degrees below the splines' own: two for cubic ones)
        width -= 1
        var left = p.narrow(b, 2, 0, width)
        var right = p.narrow(b, 2, 1, width)
        var t0 = p.narrow(t, 2, 0, width)
        var t1 = p.narrow(t, 2, 1, width)
        var tq = p.narrow(t, 2, q, width)
        var tq1 = p.narrow(t, 2, q + 1, width)
        var rise = p.sub(at, t0)
        var span = p.sub(tq, t0)
        var up = _over_span(p, rise, span)
        var fall = p.sub(tq1, at)
        var span1 = p.sub(tq1, t1)
        var down = _over_span(p, fall, span1)
        var one = p.mul(up, left)
        var two = p.mul(down, right)
        b = p.add(one, two)
    var left = p.narrow(b, 2, 0, bases)
    var right = p.narrow(b, 2, 1, bases)
    var t0 = p.narrow(t, 2, 0, bases)
    var t1 = p.narrow(t, 2, 1, bases)
    var tp = p.narrow(t, 2, degree, bases)
    var tp1 = p.narrow(t, 2, degree + 1, bases)
    var span = p.sub(tp, t0)
    var span1 = p.sub(tp1, t1)
    var one = _over_span(p, left, span)
    var two = _over_span(p, right, span1)
    var apart = p.sub(one, two)
    var slopes = p.scale(apart, Float32(degree))
    if periodic:
        var first = p.narrow(slopes, 2, 0, splines)
        var again = p.narrow(slopes, 2, splines, degree)
        var wrapped = p.pad(again, 2, 0, splines - degree)
        slopes = p.add(first, wrapped)
    if kept < splines:
        slopes = p.narrow(slopes, 2, 0, kept)
    var blocks = p.reshape(g, [n, d, kept])
    var weighted = p.mul(blocks, slopes)
    var total = p.sum(weighted, [2])
    var back = p.reshape(total, [n, d])
    if outside == "constant":
        var beyond = p.add(below, above)
        var single = p.number(beyond, Float32(1))
        var within = p.sub(single, beyond)
        var flat = p.reshape(within, [n, d])
        back = p.mul(back, flat)
    if there >= 0:
        var known = p.reshape(there, [n, d])
        back = p.mul(back, known)
    r.give(x, back)
    return True


def _over_span(mut p: RuleProgram, a: Int, span: Int) raises -> Int:
    """a / span, and a itself where the span is 0: every such a is 0 or multiplies a basis that is 0 there."""
    var none = p.number(span, Float32(0))
    var empty = p.compare(RULE_EQ, span, none)
    var safe = p.add(span, empty)
    return p.div(a, safe)


# ================================================================================================ the statements
def transformer_reads(call: RuleCall, word: String, mut names: List[String], mut dims: List[List[Int]]) raises -> Bool:
    """What the statement `word` reads of the state, and the extents; False: no rule for these arguments."""
    var x = call.array("X")
    if x < 0 or call.in_shapes[x].ndim < 1:
        return False
    if word != "unpowered":
        return True
    var d = call.in_shapes[x].d[call.in_shapes[x].ndim - 1]
    names.append(String("lambdas_"))
    dims.append([1, d])
    if call.truth("standardize", True):
        names.append(String("scaler_scale_"))
        dims.append([1, d])
    if call.whole("#anchor_", 0) == d:
        names.append(String("anchor_"))
        dims.append([1, d])
        names.append(String("anchor_kind_"))
        dims.append([1, d])
    return True


def transformer_state(call: RuleCall, mut s: RuleStatement, word: String) raises -> Int:
    """The method's formula, -1 where these arguments have none here."""
    var x = s.arg(String("X"))
    if x < 0:
        return -1
    if word == "robust":
        return tables_robust(call, s, x)
    if word == "sinh":
        return s.formula(String("0.5*c*(exp(x)-exp(-x))"), [String("x"), String("c")],
                         [x, s.constant(call.real("cofactor", 5.0))])
    return _unpowered(call, s, x) if word == "unpowered" else _named(call, s, x)


def _unpowered(call: RuleCall, mut s: RuleStatement, x: Int) raises -> Int:
    """x = T(y) of the transform T has dy/dx = 1 / T'(y): `_power`'s slope at the answer y, turned over: its exponent with the
    other sign, times the deviation."""
    if call.out_shape.count() != s.p.shapes[x].count():
        return -1
    var y = s.p.reshape(s.answer, s.p.dims(x))
    var box = call.text("method", String("yeo-johnson")) == "box-cox"
    var names: List[String] = [String("y"), String("l")]
    var values: List[Int] = [y, s.others[0]]
    var text = String("(1-l)*log(y)") if box else String("(1-l)*sign(y)*log(abs(y)+1)")
    var at = 1
    var spread = -1
    if call.truth("standardize", True):
        spread = s.others[at]
        at += 1
    if len(s.others) > at:  # (a column's anchor, in both of its numbers)
        names.append(String("t"))
        names.append(String("k"))
        values.append(s.others[at])
        values.append(s.others[at + 1])
        text += String("+where(eq(k,0),0,where(gt(k,0),l,2-l)*log(where(eq(k,0),1,abs(t))))") if box else String(
            "+where(eq(k,0),0,where(gt(k,0),l,2-l)*log(where(eq(k,0),1,abs(t)+1)))")
    var slope = s.exp(s.formula(text, names, values))
    if spread >= 0:
        slope = s.p.mul(slope, spread)
    return s.along(y, x, slope)


def _named(call: RuleCall, mut s: RuleStatement, x: Int) raises -> Int:
    """The element function a FunctionTransformer was made with."""
    var key = String("func")
    if call.name.endswith(".inverse_transform"):
        key = String("inverse_func")
    var name = call.text(key, String(""))
    if name.byte_length() == 0:
        return x if call.at(key) < 0 else -1  # (None is the identity)
    var text = String("")
    if name == "relu":
        text = String("where(gt(x,0),x,0)")
    elif name == "sigmoid" or name == "tanh" or name == "exp" or name == "log" or name == "sqrt" or name == "sin" or name == "cos":
        text = name + "(x)"
    elif name == "abs" or name == "absolute":
        text = String("abs(x)")
    elif name == "square":
        text = String("x*x")
    elif name == "reciprocal":
        text = String("1/x")
    elif name == "silu":
        text = String("x*sigmoid(x)")
    if text.byte_length() > 0:
        return s.formula(text, [String("x")], [x])
    var row = String("")
    if rule_row(SPECIAL_RULES, name, row) < 0:
        return -1  # (floor, sign and their kin are constant between their steps; the rest take numbers of their own)
    if len(rule_array_names(rule_cut(row, ord("|"))[1])) != 1:
        return -1
    return s.special(name, [x])
