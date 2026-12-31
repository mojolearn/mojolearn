# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CURVES OF SCORES, THEIR AREAS AND THE SCORES OF RANKINGS IN sample_weight, AS THEIR OWN FORMULAS (lane w1249, 2026-12-31;
docs/plans/SCIENTIFIC_COMPOSITION.md part (d), T4), answered by metricsfn/rule_rows_metrics.mojo. In the scores themselves every one is
constant between two orders of them. With f = 1 for a row of the positive class, w the weights, and for a level c

  tp(c) = the sum of w f over the rows whose score is at least c, fp(c) the same of w (1 - f), T and F the whole sums

  roc_curve, det_curve, confusion_matrix_at_thresholds     fp / F, tp / T; fp / F, (T - tp) / T; F - fp, fp, T - tp, tp at the thresholds
  precision_recall_curve                                   tp / (tp + fp), tp / T at the thresholds, and the last point (1, 0)
  metric_at_thresholds                                     the metric of ((F - fp, fp), (T - tp, tp)) at each
  average_precision_score        the sum over the rows of w f tp(s) / (tp(s) + fp(s)), over T: each row's precision at its own score
  roc_auc_score                  the sum over the rows of w (1 - f) times the weight of the positive rows above it, a tie by half, over T F;
                                 with max_fpr the trapezoids up to it, one a level, and McClish's scale
  ranking_report                 the areas and the curves
  several columns of labels, or classes against the rest: a column a problem; their mean, their mean by T, all the columns as one
                                 (micro), or a row a problem, averaged by w (samples)
  coverage_error, label_ranking_average_precision_score, label_ranking_loss, top_k_accuracy_score
                                 a constant c_i a row: sum w c / sum w (or the sum)

THE LEVELS ARE PLACES: scores and thresholds ranked together, the weights added at their places and summed from the greatest down: n log n
of the rows, no table of rows by thresholds. A ranking's row compares its labels two at a time.

REFUSED, in words: a row of weight 0 beside a curve (its score enters the thresholds with the least weight, and the curve's length jumps); a
class without weight; an answer the formula does not give again in float32.

CARE: once per node, output and set of shapes; no loop over rows. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall, RULE_EQ, RULE_GE, RULE_GT, RULE_LT, RULE_NE
from autograd.function_rule_rows import _column, _least, _row, row_places, row_sums
from autograd.function_rule_state import RuleStatement, stated_checked
from autograd.function_rule_steps import _counting, _spread
from autograd.function_rules_expr import rule_row
from core.json_schema_value import json_number_value
from core.native_json_value import JsonDoc, JSON_FALSE, JSON_NUMBER, JSON_TRUE, json_kind, json_member, json_parse
from metricsfn.rules_counts import weights_idle

comptime CURVES_RULE = 22341

comptime CURVE_NAMES: StaticString = """
metrics.roc_curve,metrics.det_curve,metrics.precision_recall_curve,metrics.confusion_matrix_at_thresholds,metrics.metric_at_thresholds|curve
metrics.ranking_report|report
metrics.roc_auc_score,metrics.average_precision_score|area
metrics.coverage_error,metrics.label_ranking_average_precision_score,metrics.label_ranking_loss,metrics.top_k_accuracy_score|rank
"""

comptime _MOST_VALUES = 67108864


def curves_find(name: String) raises -> Int:
    """The rule of function `name`, -1 for a function without one here."""
    var row = String("")
    return CURVES_RULE if rule_row(CURVE_NAMES, name, row) >= 0 else -1


def curves_words(name: String) raises -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if curves_find(name) < 0:
        return String("")
    return String(". Its rule serves sample_weight: the answer is constant in y_score between two orders of the scores")


def curves_reads(call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]) raises:
    """The thresholds, another output of the call that made the curve."""
    var at = -1
    var fewer = 0
    if call.name == "metrics.roc_curve" or call.name == "metrics.det_curve":
        at = 2
    elif call.name == "metrics.confusion_matrix_at_thresholds":
        at = 4
    elif call.name == "metrics.metric_at_thresholds":
        at = 1
    elif call.name == "metrics.precision_recall_curve":
        at = 2
        fewer = 1
    elif call.name == "metrics.ranking_report" and call.output >= 2:
        at = 4 if call.output < 5 else 7
        fewer = 1 if call.output >= 5 else 0
    if at < 0 or call.output >= at or call.out_shape.ndim != 1 or call.out_shape.d[0] <= fewer:
        return
    outputs.append(at)
    dims.append([call.out_shape.d[0] - fewer])


# ================================================================================================ sums from a level up
def _from(mut s: RuleStatement, sums: Int) -> Int:
    """The sums of each place and of those above it, along the rows of `sums`."""
    var shape = s.p.shapes[sums]
    return s.p.node(75, [sums], [1, 0, 1], List[Float32](), shape)  # (75: the session's cumsum, from the last on)


def _at_or_above(mut s: RuleStatement, scores: Int, levels: Int, v: Int) raises -> Int:
    """(1, m): for each of the `levels` (1, m) the sum of the values v (1, n) whose scores (1, n) are at least it."""
    var n = s.p.dim(scores, 1)
    var m = s.p.dim(levels, 1)
    var places = row_places(s, s.p.join([scores, levels], 1))
    var sums = row_sums(s, n + m, s.p.narrow(places, 1, 0, n), v)
    return s.picked(_from(s, sums), s.p.narrow(places, 1, n, m))


# ================================================================================================ the answers
def curves_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The function's formula for the output asked for, -1 where these arguments have none here."""
    var y = s.arg(String("y_true"))
    var scores = s.arg(String("y_score"))
    var w = s.arg(String("sample_weight"))
    if (call.complex or y < 0 or scores < 0 or w < 0 or s.wants(String("y_true")) or s.wants(String("y_score"))
            or s.wants(String("labels")) or call.is_text("pos_label")):
        return -1
    var n = s.p.dim(y, 0)
    if s.p.rank(w) != 1 or s.p.dim(w, 0) != n or s.p.dim(scores, 0) != n:
        return -1
    var row = String("")
    _ = rule_row(CURVE_NAMES, call.name, row)
    var made: Int
    if row.endswith("|rank"):
        made = _rank(call, s, y, scores, w)
    elif row.endswith("|area"):
        made = _areas(call, s, y, scores, w)
    elif s.p.shapes[scores].count() != n or s.p.shapes[y].count() != n:
        return -1
    elif row.endswith("|report") and call.output < 2:
        var each = _area(s, _row(s, _positive(call, s, y)), _row(s, scores), _row(s, w), call.output == 0, 1.0)
        made = s.p.line(each)
    else:
        made = _curve(call, s, y, scores, w)
    if made >= 0:
        stated_checked(s, made, s.answer)
    return made


def _positive(call: RuleCall, mut s: RuleStatement, y: Int) raises -> Int:
    """1 for a row of the positive class: pos_label, else the greatest label (1 of {0, 1} and {-1, 1})."""
    if call.at("pos_label") >= 0:
        return s.hold(s.p.compare(RULE_EQ, s.p.line(y), s.constant(call.real("pos_label", 1.0))))
    return s.hold(s.p.compare(RULE_EQ, s.p.line(y), s.p.worst(y)))


def _curve(call: RuleCall, mut s: RuleStatement, y: Int, scores: Int, w: Int) raises -> Int:
    if len(s.others) != 1:
        return -1  # (the thresholds themselves: scores, handed back)
    s.refuse(weights_idle(s, w), String("a weight is 0, and its row's score is a threshold for any greater one"))
    var at_thresholds = call.name == "metrics.metric_at_thresholds"
    var f: Int
    if at_thresholds:
        f = s.hold(s.p.compare(RULE_EQ, s.p.line(y), s.constant(1.0)))
    else:
        f = _positive(call, s, y)
    var good = s.p.mul(w, f)
    var bad = s.p.sub(w, good)
    var levels = s.hold(_row(s, s.others[0]))
    var line = _row(s, scores)
    var tp = s.p.line(_at_or_above(s, line, levels, _row(s, good)))
    var fp = s.p.line(_at_or_above(s, line, levels, _row(s, bad)))
    var all_good = s.total(good)
    var all_bad = s.total(bad)
    if at_thresholds:
        return _metric(call, s, tp, fp, all_good, all_bad)
    if call.name == "metrics.confusion_matrix_at_thresholds":
        if call.output == 0:
            return s.p.sub(all_bad, fp)
        if call.output == 1:
            return fp
        return s.p.sub(all_good, tp) if call.output == 2 else tp
    var which = call.output
    var by_recall = call.name == "metrics.precision_recall_curve"
    if call.name == "metrics.ranking_report":
        by_recall = which >= 5
        which = which - 5 if by_recall else which - 2
    if by_recall:
        var made = s.p.div(tp, s.p.add(tp, fp) if which == 0 else all_good)
        return s.p.join([made, s.constant(1.0 if which == 0 else 0.0)], 0)
    if which == 0:
        return s.p.div(fp, all_bad)
    if call.name == "metrics.det_curve":
        return s.p.div(s.p.sub(all_good, tp), all_good)
    return s.p.div(tp, all_good)


# ================================================================================================ a metric at each threshold
def _given_number(call: RuleCall, name: String, default: Float64) raises -> Float64:
    """Member `name` of metric_params: a number, or a truth value as 1 or 0."""
    if call.arguments.byte_length() == 0:
        return default
    var doc = JsonDoc()
    var raw = List[UInt8](capacity=call.arguments.byte_length())
    raw.extend(call.arguments.as_bytes())
    var root = json_parse(doc, raw)
    var held = json_member(doc, root, String("metric_params"))
    if held < 0:
        return default
    var at = json_member(doc, held, name)
    if at < 0:
        return default
    var kind = json_kind(doc, at)
    if kind == JSON_TRUE:
        return 1.0
    if kind == JSON_FALSE:
        return 0.0
    return json_number_value(doc.text[at].copy()) if kind == JSON_NUMBER else default


def _metric(call: RuleCall, mut s: RuleStatement, tp: Int, fp: Int, all_good: Int, all_bad: Int) raises -> Int:
    """The metric of the predictions "score at least the threshold". p, q: the rows rightly and wrongly told positive; T, F the rows of the
    two classes. Of the class 0 (pos_label) the roles are exchanged."""
    var name = call.text("metric_func", String(""))
    if name.startswith("metrics."):
        var short_name = String(name[byte=8:])  # (a temporary: a slice is not assigned back to its source)
        name = short_name^
    var p = tp
    var q = fp
    var t = all_good
    var f = all_bad
    if _given_number(call, String("pos_label"), 1.0) == 0.0:
        p = s.p.sub(all_bad, fp)
        q = s.p.sub(all_good, tp)
        t = all_bad
        f = all_good
    var text: String
    if name == "accuracy_score" or name == "zero_one_loss" or name == "hamming_loss":
        text = String("p+F-q") if name == "accuracy_score" else String("T-p+q")
        if name == "hamming_loss" or _given_number(call, String("normalize"), 1.0) != 0.0:
            text = String("(") + text + ")/(T+F)"
    elif name == "balanced_accuracy_score":
        text = String("(p/T+(F-q)/F)/2")
        if _given_number(call, String("adjusted"), 0.0) != 0.0:
            text = String("p/T+(F-q)/F-1")
    elif name == "cohen_kappa_score":
        text = String("W=T+F; 1-(T-p+q)*W/((W-p-q)*T+(p+q)*F)")
    elif name == "matthews_corrcoef":
        # (at the least threshold every row is told positive: 0 for all weights)
        text = String("W=T+F; g=(p+q)/W; v=g*(1-g)*(T/W)*(F/W); where(gt(v,0.0000001),(p/W-g*T/W)/sqrt(where(gt(v,0.0000001),v,1)),0)")
    else:
        var instead = s.constant(_given_number(call, String("zero_division"), 0.0))
        var above = p
        var below: Int
        if name == "precision_score":
            below = s.p.add(p, q)
        elif name == "recall_score":
            below = t
        elif name == "jaccard_score":
            below = s.p.add(t, q)
        elif name == "f1_score" or name == "fbeta_score":
            var beta = 1.0 if name == "f1_score" else _given_number(call, String("beta"), 1.0)
            above = s.p.scale(p, Float32(1.0 + beta * beta))
            below = s.p.add(s.p.scale(t, Float32(beta * beta)), s.p.add(p, q))
        else:
            return -1
        return s.formula(String("where(gt(d,0),a/where(gt(d,0),d,1),z)"), [String("a"), String("d"), String("z")],
                         [above, below, instead])
    return s.formula(text, [String("p"), String("q"), String("T"), String("F")], [p, q, t, f])


# ================================================================================================ areas
def _area(mut s: RuleStatement, f: Int, scores: Int, w: Int, roc: Bool, most: Float64) raises -> Int:
    """(r, 1): the area of each row's problem, f, scores and w being (r, m): under the ROC curve, up to the false positive rate `most`, or
    the average precision."""
    var r = s.p.dim(scores, 0)
    var m = s.p.dim(scores, 1)
    var places = row_places(s, scores)
    var good = s.p.mul(w, f)
    var above = row_sums(s, m, places, good)
    var good_from = s.picked(_from(s, above), places)
    var all_good = s.p.sum(good, [1])
    if not roc:
        var all_from = s.picked(_from(s, row_sums(s, m, places, w)), places)
        return s.p.div(s.p.sum(s.p.mul(good, s.p.div(good_from, all_from)), [1]), all_good)
    var bad = s.p.sub(w, good)
    var all_bad = s.p.sum(bad, [1])
    var good_here = s.picked(above, places)
    if most >= 1.0:
        var middle = s.p.sub(good_from, s.p.scale(good_here, Float32(0.5)))
        return s.p.div(s.p.sum(s.p.mul(bad, middle), [1]), s.p.mul(all_good, all_bad))
    # one trapezoid a level, from the rates (F, T) above it to (G, S) with it; each of the level's c rows holds its share
    var sums = row_sums(s, m, places, bad)
    var bad_from = s.picked(_from(s, sums), places)
    var bad_here = s.picked(sums, places)
    var count = s.hold(s.picked(row_sums(s, m, places, s.p.full([r, m], Float32(1))), places))
    var g1 = s.p.div(bad_from, all_bad)
    var g0 = s.p.div(s.p.sub(bad_from, bad_here), all_bad)
    var t1 = s.p.div(good_from, all_good)
    var t0 = s.p.div(s.p.sub(good_from, good_here), all_good)
    var limit = s.constant(most)
    var each = s.formula(
        String("where(le(G,m),(G-F)*(S+T)/2,where(lt(F,m),(m-F)*(2*T+(S-T)*(m-F)/where(gt(G,F),G-F,1))/2,0))/c"),
        [String("F"), String("G"), String("T"), String("S"), String("m"), String("c")], [g0, g1, t0, t1, limit, count])
    return s.formula(String("(1+(a-m*m/2)/(m-m*m/2))/2"), [String("a"), String("m")], [s.p.sum(each, [1]), limit])


def _areas(call: RuleCall, mut s: RuleStatement, y: Int, scores: Int, w: Int) raises -> Int:
    var roc = call.name == "metrics.roc_auc_score"
    var most = 1.0
    if roc and call.at("max_fpr") >= 0:
        most = call.real("max_fpr", 1.0)
    var n = s.p.dim(y, 0)
    var c = s.p.shapes[scores].count() // n
    if c == 1:
        if s.p.shapes[y].count() != n:
            return -1
        var f: Int
        if roc:
            f = s.hold(s.p.compare(RULE_EQ, s.p.line(y), s.p.worst(y)))
        else:
            f = s.hold(s.p.compare(RULE_EQ, s.p.line(y), s.constant(call.real("pos_label", 1.0))))
        return s.p.line(_area(s, _row(s, f), _row(s, scores), _row(s, w), roc, most))
    var flags: Int  # (n, c)
    if s.p.shapes[y].count() == n:
        # the classes against the rest, in their order
        flags = s.hold(s.p.compare(RULE_EQ, _places_of(s, y, s.arg(String("labels"))), _row(s, _counting(s.p, c))))
    else:
        if s.p.shapes[y].count() != n * c:
            return -1
        flags = s.hold(s.p.compare(RULE_NE, y, s.p.full([1, 1], Float32(0))))
    var average = call.text("average", String("macro"))
    if call.named("average") and call.at("average") < 0:
        average = String("none")
    var column = _column(s, w)
    if average == "samples":
        var ones = s.p.full([n, c], Float32(1))
        var each = s.p.line(_area(s, flags, scores, ones, roc, most))
        return s.p.div(s.total(s.p.mul(each, w)), s.total(w))
    var wide = _spread(s.p, column, [n, c])
    if average == "micro":
        return s.p.line(_area(s, _row(s, flags), _row(s, scores), _row(s, wide), roc, most))
    var turned = s.p.transpose(wide)
    var own = s.p.transpose(flags)
    var each = s.p.line(_area(s, own, s.p.transpose(scores), turned, roc, most))
    if average == "none":
        return each
    if average == "macro":
        return s.mean(each, [0])
    if average != "weighted":
        return -1
    var share = s.p.line(s.p.sum(s.p.mul(own, turned), [1]))
    return s.p.div(s.total(s.p.mul(each, share)), s.total(share))


def _places_of(mut s: RuleStatement, y: Int, labels: Int) raises -> Int:
    """(n, 1): the place of each row's class among `labels` in ascending order, or among the classes the rows hold."""
    if labels < 0:
        return _column(s, row_places(s, _row(s, y)))
    return s.hold(s.p.sum(s.p.compare(RULE_LT, _row(s, labels), _column(s, y)), [1]))


# ================================================================================================ rankings
def _rank(call: RuleCall, mut s: RuleStatement, y: Int, scores: Int, w: Int) raises -> Int:
    var n = s.p.dim(y, 0)
    var c = s.p.shapes[scores].count() // n
    var each: Int
    if call.name == "metrics.top_k_accuracy_score":
        if s.p.shapes[y].count() != n:
            return -1
        var k = call.whole("k", 2)
        var places = _places_of(s, y, s.arg(String("labels")))
        if c == 1:
            # one score a row, of the greater of two classes: above 1/2 of probabilities, above 0 of decisions
            if k > 1:
                each = s.p.full([n], Float32(1))
            else:
                var line = s.p.line(scores)
                var least = _least(s, line, [0])
                var edge = s.formula(String("ge(a,0)*le(b,1)/2"), [String("a"), String("b")], [least, s.p.worst(line)])
                each = s.p.compare(RULE_EQ, s.p.compare(RULE_GT, line, edge), s.p.line(places))
        else:
            # a tie goes to the later class
            var numbers = _row(s, _counting(s.p, c))
            var own = s.p.compare(RULE_EQ, places, numbers)
            var mine = s.p.sum(s.p.mul(own, scores), [1])
            var before = s.p.add(s.p.compare(RULE_GT, scores, mine),
                                 s.p.mul(s.p.compare(RULE_EQ, scores, mine), s.p.compare(RULE_GT, numbers, places)))
            each = s.p.compare(RULE_LT, s.p.line(s.p.sum(before, [1])), s.constant(Float64(k)))
        var total = s.total(s.p.mul(w, s.hold(each)))
        return s.p.div(total, s.total(w)) if call.truth("normalize", True) else total
    if s.p.shapes[y].count() != n * c or c < 2 or n * c * c > _MOST_VALUES:
        return -1
    var flags = s.p.compare(RULE_NE, y, s.p.full([1, 1], Float32(0)))
    var count = s.p.sum(flags, [1])
    var least_own = s.p.reshape(scores, [n, c, 1])
    var others = s.p.reshape(scores, [n, 1, c])
    var at_least = s.p.compare(RULE_GE, others, least_own)  # (n, j, k): label k's score is at least label j's
    if call.name == "metrics.coverage_error":
        # the labels down to the lowest that is true
        var needed = s.p.reshape(s.p.sum(at_least, [2]), [n, c])
        each = s.p.largest(s.p.mul(needed, flags), [1])
    elif call.name == "metrics.label_ranking_loss":
        # the pairs of a true and a false label that stand the wrong way about, a tie among them
        var wrong = s.p.mul(at_least, s.p.reshape(s.p.compare(RULE_EQ, flags, s.p.full([1, 1], Float32(0))), [n, 1, c]))
        var pairs = s.p.sum(s.p.mul(s.p.reshape(s.p.sum(wrong, [2]), [n, c]), flags), [1])
        each = s.formula(String("P=t*(c-t); where(gt(P,0),p/where(gt(P,0),P,1),0)"), [String("p"), String("t"), String("c")],
                         [pairs, count, s.p.full([1, 1], Float32(c))])
    else:
        var ranks = s.p.reshape(s.p.sum(at_least, [2]), [n, c])
        var true_ranks = s.p.reshape(s.p.sum(s.p.mul(at_least, s.p.reshape(flags, [n, 1, c])), [2]), [n, c])
        var shares = s.p.sum(s.p.mul(flags, s.p.div(true_ranks, ranks)), [1])
        each = s.formula(String("where(gt(t,0)*lt(t,c),p/where(gt(t,0),t,1),1)"), [String("p"), String("t"), String("c")],
                         [shares, count, s.p.full([1, 1], Float32(c))])
    return s.p.div(s.total(s.p.mul(w, s.hold(s.p.line(each)))), s.total(w))
