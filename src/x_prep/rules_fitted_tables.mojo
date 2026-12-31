# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ANSWERS READ FROM A TABLE THAT A FIT MADE, THROUGH THE FIT (lane w1249, 2026-12-31; docs/plans/SCIENTIFIC_COMPOSITION.md part (f)),
answered by x_prep/rule_rows_transformers.mojo. What is given at the call (a bin's number, a category, any row at all) picks an entry of the
table and is a choice; the entries are formulas of the data the table was fitted on:

  KBinsDiscretizer.inverse_transform   the middle of the bin, (e_b + e_b+1) / 2, of the edges e in the fit's X: strategy='uniform'
                                       low + (high - low) k / B; 'quantile' an order statistic or the mean of two (averaged_inverted_cdf),
                                       or between two ('linear')
  TargetEncoder.transform              the encoding of a category c, in the fit's y (a continuous one): r mean_c + (1 - r) mean, with
                                       r = n_c / (n_c + smooth), or smooth='auto' r = V n_c / (V n_c + v_c), V and v_c the variances of y
  DummyRegressor.predict               the weighted mean of the fit's y; its median or quantile (without weights)
  DummyClassifier.predict_proba        strategy='prior': the classes' weighted shares, in the fit's sample_weight

REFUSED in words: strategy='kmeans' and subsampled edges, a categorical target's encodings (labels), the cross-fitted fit_transform, a
strategy that draws or decides; and whatever the formula does not give again in float32 (edges that fell together).

CARE: once per node, output and set of shapes; the loop is over the bins. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall, RULE_EQ, RULE_GT
from autograd.function_rule_rows import _column, _least, _row, row_places
from autograd.function_rule_state import RuleStatement, stated_checked
from autograd.function_rule_steps import _counting, _index, _spread
from autograd.member_family import MEMBER_FIT_ROWS, MEMBER_FIT_TARGET, MEMBER_FIT_WEIGHTS
from core.member_schema_types import SCHEMA_VALUE_NUMBERS

comptime _MOST_VALUES = 67108864


def fitted_table_words(word: String) -> Bool:
    """Whether `word` is one of the statements here."""
    return word == "edges" or word == "encoded" or word == "dummy"


def fitted_table_state(call: RuleCall, mut s: RuleStatement, word: String) raises -> Int:
    """Statement `word`; -1: none for these arguments (module note)."""
    var made: Int
    if word == "edges":
        made = _middles(call, s)
    elif word == "encoded":
        made = _encoded(call, s)
    else:
        made = _dummy(call, s)
    if made >= 0:
        stated_checked(s, made, s.answer)
    return made


def _level(mut s: RuleStatement, ordered: Int, q: Float64, averaged: Bool) raises -> Int:
    """(c, 1): the q-quantile of each ascending row of `ordered` (c, m): between two values, or (`averaged`) the first whose share
    reaches q, or the mean of it and the next where it reaches it exactly."""
    var m = s.p.dim(ordered, 1)
    if averaged:
        var place = q * Float64(m)
        var whole = Int(place + 1e-9)
        var exact = abs(place - Float64(whole)) < 1e-9
        var first = whole - 1 if exact else whole
        var second = whole if exact else first
        first = min(max(first, 0), m - 1)
        second = min(max(second, 0), m - 1)
        return s.p.scale(s.p.add(s.p.narrow(ordered, 1, first, 1), s.p.narrow(ordered, 1, second, 1)), Float32(0.5))
    var place = q * Float64(m - 1)
    var low = min(Int(place), m - 1)
    var high = min(low + 1, m - 1)
    var share = place - Float64(low)
    return s.p.add(s.p.scale(s.p.narrow(ordered, 1, low, 1), Float32(1.0 - share)), s.p.scale(s.p.narrow(ordered, 1, high, 1), Float32(share)))


def _middles(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var x = s.arg(String(MEMBER_FIT_ROWS))
    var given = s.arg(String("X"))
    var bins = call.whole("n_bins", 5)
    var at = call.at("n_bins")
    if (x < 0 or given < 0 or s.p.rank(x) != 2 or s.p.rank(given) != 2 or bins < 1 or bins > 1024
            or at >= 0 and call.values[at].kind == SCHEMA_VALUE_NUMBERS or call.text("encode", String("onehot")) != "ordinal"
            or call.whole("subsample", 200000) < s.p.dim(x, 0)):
        return -1
    var d = s.p.dim(x, 1)
    var n = s.p.dim(given, 0)
    if s.p.dim(given, 1) != d:
        return -1
    var strategy = call.text("strategy", String("quantile"))
    var turned = s.p.transpose(x)
    var levels = List[Int]()
    if strategy == "uniform":
        var low = _least(s, turned, [1])
        var width = s.p.sub(s.p.largest(turned, [1]), low)
        for k in range(bins + 1):  # driver-loop: over the bins' edges
            levels.append(s.p.add(low, s.p.scale(width, Float32(Float64(k) / Float64(bins)))))
    elif strategy == "quantile":
        var by = call.text("quantile_method", String("averaged_inverted_cdf"))
        if by != "averaged_inverted_cdf" and by != "linear":
            return -1
        var ordered = s.sorted(turned)
        for k in range(bins + 1):  # driver-loop: over the bins' edges
            levels.append(_level(s, ordered, Float64(k) / Float64(bins), by != "linear"))
    else:
        return -1
    var edges = s.p.join(levels, 1)  # (d, bins + 1)
    var middles = s.p.scale(s.p.add(s.p.narrow(edges, 1, 0, bins), s.p.narrow(edges, 1, 1, bins)), Float32(0.5))
    var columns = _spread(s.p, _row(s, _counting(s.p, d)), [n, d])
    return _index(s.p, middles, [columns, s.hold(given)], [n, d])


def _encoded(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var x = s.arg(String(MEMBER_FIT_ROWS))
    var y = s.arg(String(MEMBER_FIT_TARGET))
    var given = s.arg(String("X"))
    if (x < 0 or y < 0 or given < 0 or s.p.rank(x) != 2 or s.p.rank(given) != 2 or call.in_ids[call.array(MEMBER_FIT_TARGET)]
            or call.at("categories") >= 0 and not call.is_text("categories")):
        return -1
    var m = s.p.dim(x, 0)
    var d = s.p.dim(x, 1)
    var n = s.p.dim(given, 0)
    if s.p.shapes[y].count() != m or s.p.dim(given, 1) != d or n * m * d > _MOST_VALUES or call.out_shape.count() != n * d:
        return -1
    y = s.p.line(y)
    var kind = call.text("target_type", String("auto"))
    if kind == "auto":
        # (a float target that holds whole numbers alone is read as labels: names, which no gradient passes in)
        s.refuse(s.p.compare(RULE_EQ, s.p.worst(s.formula(String("abs(y-floor(y))"), [String("y")], [s.hold(y)])), s.constant(0.0)),
                 String("every target is a whole number, which target_type='auto' reads as labels: give target_type='continuous'"))
    elif kind != "continuous":
        return -1
    # (n, d, m): 1 where row m of the fit holds the category asked for in column d
    var same = s.hold(s.p.compare(RULE_EQ, s.p.reshape(given, [n, d, 1]), s.p.reshape(s.p.transpose(x), [1, d, m])))
    var count = s.p.sum(same, [2])
    var mean = s.mean(y, [0])
    var held_count = s.hold(s.formula(String("where(gt(c,0),c,1)"), [String("c")], [count]))
    var own = s.p.div(s.p.sum(s.p.mul(same, y), [2]), held_count)
    var share: Int
    if call.at("smooth") < 0 or call.is_text("smooth"):
        var off = s.p.sub(y, mean)
        var whole = s.mean(s.p.mul(off, off), [0])
        var apart = s.p.sub(y, own)
        var inside = s.p.div(s.p.sum(s.p.mul(same, s.p.mul(apart, apart)), [2]), held_count)
        share = s.formula(String("v*c/(v*c+w)"), [String("v"), String("c"), String("w")], [whole, count, inside])
    else:
        share = s.formula(String("c/(c+m)"), [String("c"), String("m")], [count, s.constant(call.real("smooth", 0.0))])
    var known = s.hold(s.p.compare(RULE_GT, count, s.p.full([1, 1, 1], Float32(0))))
    var made = s.p.add(s.p.mul(share, own), s.p.mul(s.p.sub(s.p.full([1, 1, 1], Float32(1)), share), mean))
    return s.p.reshape(s.p.pick(known, made, mean), [n, d])  # (a category the fit did not see: the mean)


def _dummy(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var y = s.arg(String(MEMBER_FIT_TARGET))
    var w = s.arg(String(MEMBER_FIT_WEIGHTS))
    if y < 0 or call.out_shape.ndim < 1:
        return -1
    var m = s.p.dim(y, 0)
    var n = call.out_shape.d[0]
    if w < 0:
        w = s.p.full([m], Float32(1))
    var column = _column(s, w)
    var one: Int  # (1, c): the row that is every row's answer
    if call.name.startswith("DummyClassifier."):
        if call.text("strategy", String("prior")) != "prior" or s.p.shapes[y].count() != m or call.out_shape.ndim != 2:
            return -1
        var codes = row_places(s, _row(s, s.p.values(y, call.in_ids[call.array(MEMBER_FIT_TARGET)])))
        var is_in = s.hold(s.p.compare(RULE_EQ, s.p.reshape(codes, [m, 1]), _row(s, _counting(s.p, call.out_shape.d[1]))))
        one = s.p.div(s.p.sum(s.p.mul(is_in, column), [0]), s.total(w))
        if call.name.endswith("_log_proba"):
            one = s.log(one)
    else:
        if call.in_ids[call.array(MEMBER_FIT_TARGET)]:
            return -1
        var t = s.p.shapes[y].count() // m
        var table = s.p.reshape(y, [m, t])
        var strategy = call.text("strategy", String("mean"))
        if strategy == "mean":
            one = s.p.div(s.p.sum(s.p.mul(table, column), [0]), s.total(w))
        elif (strategy == "median" or strategy == "quantile") and s.arg(String(MEMBER_FIT_WEIGHTS)) < 0:
            var q = 0.5 if strategy == "median" else call.real("quantile", 0.5)
            one = s.p.transpose(_level(s, s.sorted(s.p.transpose(table)), q, False))
        else:
            return -1
    if call.out_shape.count() != n * s.p.dim(one, 1):
        return -1
    return _spread(s.p, one, [n, s.p.dim(one, 1)])
