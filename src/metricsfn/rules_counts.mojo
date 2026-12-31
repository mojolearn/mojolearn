# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SCORES OF PREDICTED CLASSES IN sample_weight, AS THEIR OWN FORMULAS (lane w1249, 2026-12-31; docs/plans/SCIENTIFIC_COMPOSITION.md
part (d), T4), answered by metricsfn/rule_rows_metrics.mojo. Which row holds which class is constant; every score here is made of WEIGHTED
COUNTS, sums of the rows' weights w, so its derivative in w is that of the ratio it is. With, by class k,

  H_k = the weight of the rows of class k that are told k, T_k = of the rows of class k, P_k = of the rows told k, W = sum w

  accuracy_score, zero_one_loss, hamming_loss      sum w h / W, 1 less it, sum w m / (k W); without normalize, the sums
  precision, recall, F_b, Jaccard                  H / P, H / T, (1 + b^2) H / (b^2 T + P), H / (T + P - H); micro: of the classes' sums;
                                                   macro: their mean; weighted: by T; samples: of each row's labels, averaged by w
  confusion_matrix, multilabel_confusion_matrix    the sums, over their row's, their column's or the whole sum as asked
  balanced_accuracy_score                          the mean of H / T over the classes that have rows
  class_likelihood_ratios                          (tp / T) / (fp / F), (fn / T) / (tn / F)
  cohen_kappa_score                                1 - O / E, O = sum w |i - j|^q, E the same sum of T_i P_j / W, q = 0, 1, 2
  matthews_corrcoef                                (sum H - sum T P) / sqrt((1 - sum T^2)(1 - sum P^2)), of shares of W

THE CLASSES ARE PLACES: a label's place is its rank among the labels of the two arrays, or its place in `labels`; a class's sums are the
rows' weights added at their places. n log n of the rows for the ranks and one line a class; no table of pairs.

A DENOMINATOR OF 0 that no row's weight enters is 0 for every w: the function answers its fixed number (zero_division) there, and the
slope is 0. One that is 0 because the weights of its rows are (`idle`, how many such rows) is refused: the least weight moves the answer by
a jump.
REFUSED too, in words: a gradient in the labels (names, no numbers), and an answer that the formula does not give again in float32.

CARE: once per node, output and set of shapes; the loops are over a few names. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall, RULE_EQ, RULE_LT, RULE_NE
from autograd.function_rule_rows import _column, _row, _running
from autograd.function_rule_state import RuleStatement, stated_checked
from autograd.function_rule_steps import _add_at, _counting, _index, _spread
from autograd.function_rules_expr import rule_row

comptime COUNTS_RULE = 22340

comptime COUNT_NAMES: StaticString = """
metrics.accuracy_score,metrics.zero_one_loss,metrics.hamming_loss|share
metrics.precision_score,metrics.recall_score,metrics.f1_score,metrics.fbeta_score,metrics.jaccard_score,metrics.precision_recall_fscore_support|ratio
metrics.confusion_matrix,metrics.multilabel_confusion_matrix|table
metrics.balanced_accuracy_score,metrics.class_likelihood_ratios,metrics.cohen_kappa_score,metrics.matthews_corrcoef|whole
"""

comptime _MOST_VALUES = 67108864


def counts_find(name: String) raises -> Int:
    """The rule of function `name`, -1 for a function without one here."""
    var row = String("")
    return COUNTS_RULE if rule_row(COUNT_NAMES, name, row) >= 0 else -1


def counts_words(name: String) raises -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if counts_find(name) < 0:
        return String("")
    return String(". Its rule serves sample_weight, of classes given as numbers: a label is a name, and the score counts it")


# ================================================================================================ places and sums
def row_places(mut s: RuleStatement, rows: Int) raises -> Int:
    """The place of each value of a row of `rows` (r, m) among the row's different values in ascending order, 0 first."""
    var r = s.p.dim(rows, 0)
    var m = s.p.dim(rows, 1)
    if m == 1:
        return s.p.full([r, 1], Float32(0))
    var still = s.hold(rows)
    var order = s.places(still, False)
    var up = s.picked(still, order)
    var steps = s.p.compare(RULE_NE, s.p.narrow(up, 1, 1, m - 1), s.p.narrow(up, 1, 0, m - 1))
    var numbers = _running(s, s.p.pad(steps, 1, 1, 0), 1, False)
    return s.hold(row_sums(s, m, order, numbers))


def row_sums(mut s: RuleStatement, bins: Int, places: Int, v: Int) raises -> Int:
    """(r, bins): row by row, the values v (r, m) added at their `places` (r, m)."""
    var r = s.p.dim(places, 0)
    var m = s.p.dim(places, 1)
    var lines = _spread(s.p, s.p.reshape(_counting(s.p, r), [r, 1]), [r, m])
    return _add_at(s.p, [r, bins], [lines, places], [r, m], v)


def weights_idle(mut s: RuleStatement, w: Int) raises -> Int:
    """1 where a weight is 0."""
    return s.hold(s.p.compare(RULE_EQ, w, s.p.number(w, Float32(0))))


def share_of(mut s: RuleStatement, above: Int, below: Int, idle: Int, instead: Float64) raises -> Int:
    """above / below, `instead` where below is 0 for every weight (module note, A DENOMINATOR OF 0)."""
    s.refuse(s.formula(String("le(d,0)*gt(z,0)"), [String("d"), String("z")], [below, idle]),
             String("a sum of weights that the score divides by is 0 because its rows' weights are, where the score jumps"))
    return s.formula(String("where(gt(d,0),a/where(gt(d,0),d,1),z)"), [String("a"), String("d"), String("z")],
                     [above, below, s.constant(instead)])


struct Classed(Movable):
    """The two label arrays as places among `bins` classes, each with whether its label is one of the classes."""
    var bins: Int
    var own: Int
    var told: Int
    var in_own: Int
    var in_told: Int
    #: (bins): 1 for a class that is there
    var live: Int

    def __init__(out self):
        self.bins = 0
        self.own = -1
        self.told = -1
        self.in_own = -1
        self.in_told = -1
        self.live = -1

    def sums(self, mut s: RuleStatement, places: Int, v: Int) raises -> Int:
        """(bins): the values v of the rows added at their `places`."""
        return s.p.line(row_sums(s, self.bins, _row(s, places), _row(s, v)))


struct Tally(Movable):
    """The weights of each class (module note: H, T, P), and how many rows of weight 0 the last two hold."""
    var hits: Int
    var own: Int
    var told: Int
    var idle_own: Int
    var idle_told: Int

    def __init__(out self, hits: Int, own: Int, told: Int, idle_own: Int, idle_told: Int):
        self.hits = hits
        self.own = own
        self.told = told
        self.idle_own = idle_own
        self.idle_told = idle_told

    def first(mut self, mut s: RuleStatement, k: Int) raises:
        """Of the first k classes."""
        self.hits = s.p.narrow(self.hits, 0, 0, k)
        self.own = s.p.narrow(self.own, 0, 0, k)
        self.told = s.p.narrow(self.told, 0, 0, k)
        self.idle_own = s.p.narrow(self.idle_own, 0, 0, k)
        self.idle_told = s.p.narrow(self.idle_told, 0, 0, k)

    def together(mut self, mut s: RuleStatement) raises:
        """Of all the classes."""
        self.hits = s.total(self.hits)
        self.own = s.total(self.own)
        self.told = s.total(self.told)
        self.idle_own = s.total(self.idle_own)
        self.idle_told = s.total(self.idle_told)


def _among(mut s: RuleStatement, labels: Int, v: Int, mut inside: Int) raises -> Int:
    """The place in `labels` of each value of v; `inside`: 1 where it is there."""
    var m = s.p.shapes[labels].count()
    var same = s.p.compare(RULE_EQ, _column(s, v), _row(s, labels))
    inside = s.hold(s.p.line(s.p.sum(same, [1])))
    return s.hold(s.p.line(s.p.matmul(same, s.p.reshape(_counting(s.p, m), [m, 1]))))


def classed(mut s: RuleStatement, t: Int, q: Int, labels: Int) raises -> Classed:
    """The rows' classes of the labels t and q, two lines of n."""
    var c = Classed()
    var n = s.p.dim(t, 0)
    if labels >= 0:
        var in_own = -1
        var in_told = -1
        c.bins = s.p.shapes[labels].count()
        c.own = _among(s, labels, t, in_own)
        c.told = _among(s, labels, q, in_told)
        c.in_own = in_own
        c.in_told = in_told
        c.live = s.p.full([c.bins], Float32(1))
        return c^
    c.bins = 2 * n
    var places = s.p.line(row_places(s, _row(s, s.p.join([t, q], 0))))
    c.own = s.hold(s.p.narrow(places, 0, 0, n))
    c.told = s.hold(s.p.narrow(places, 0, n, n))
    c.in_own = s.p.full([n], Float32(1))
    c.in_told = c.in_own
    c.live = s.hold(s.p.compare(RULE_LT, _counting(s.p, c.bins), s.p.add(s.p.worst(places), s.constant(1.0))))
    return c^


def _tally(mut s: RuleStatement, c: Classed, w: Int, inside: Bool) raises -> Tally:
    """The classes' weights; `inside`: of the rows whose two labels are both classes (a table's), else T of every row whose own label
    is one and P of every row told one."""
    var idle = weights_idle(s, w)
    var both = s.p.mul(c.in_own, c.in_told)
    var of_own = both if inside else c.in_own
    var of_told = both if inside else c.in_told
    var hit = s.hold(s.p.mul(s.p.compare(RULE_EQ, c.own, c.told), both))
    return Tally(c.sums(s, c.own, s.p.mul(w, hit)), c.sums(s, c.own, s.p.mul(w, of_own)), c.sums(s, c.told, s.p.mul(w, of_told)),
                 c.sums(s, c.own, s.p.mul(idle, of_own)), c.sums(s, c.told, s.p.mul(idle, of_told)))


def _flagged_labels(mut s: RuleStatement, v: Int, labels: Int) raises -> Int:
    """A matrix of labels, one a column, as 0 and 1; the columns `labels` names, where they are given."""
    var flags = s.hold(s.p.compare(RULE_NE, v, s.p.full([1, 1], Float32(0))))
    if labels < 0:
        return flags
    var k = s.p.shapes[labels].count()
    return s.p.transpose(_index(s.p, s.p.transpose(flags), [s.p.line(labels)], [k]))


# ================================================================================================ the scores
def counts_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The function's formula for the output asked for, -1 where these arguments have none here."""
    if call.complex:
        return -1
    var first = String("y1") if call.name == "metrics.cohen_kappa_score" else String("y_true")
    var second = String("y2") if call.name == "metrics.cohen_kappa_score" else String("y_pred")
    var t = s.arg(first)
    var q = s.arg(second)
    var w = s.arg(String("sample_weight"))
    var labels = s.arg(String("labels"))
    if t < 0 or q < 0 or w < 0 or s.wants(first) or s.wants(second) or s.wants(String("labels")):
        return -1
    var n = s.p.dim(t, 0)
    if s.p.rank(w) != 1 or s.p.dim(w, 0) != n or s.p.shapes[t].count() != s.p.shapes[q].count():
        return -1
    if labels >= 0 and n * s.p.shapes[labels].count() > _MOST_VALUES:
        return -1
    var row = String("")
    _ = rule_row(COUNT_NAMES, call.name, row)
    var made = -1
    var several = s.p.rank(t) == 2 and s.p.dim(t, 1) > 1
    var k = s.p.shapes[t].count() // n
    if row.endswith("|share"):
        made = _shares(call, s, s.p.reshape(t, [n, k]), s.p.reshape(q, [n, k]), w)
    elif several:
        # several labels a row: the columns are the classes
        var a = _flagged_labels(s, s.p.reshape(t, [n, k]), labels)
        var b = _flagged_labels(s, s.p.reshape(q, [n, k]), labels)
        if row.endswith("|ratio"):
            made = _ratios_of_columns(call, s, a, b, w)
        elif call.name == "metrics.multilabel_confusion_matrix":
            made = _tables_of_columns(call, s, a, b, w)
    elif row.endswith("|ratio"):
        made = _ratios(call, s, s.p.line(t), s.p.line(q), w, labels)
    elif row.endswith("|table"):
        made = _tables(call, s, s.p.line(t), s.p.line(q), w, labels)
    else:
        made = _wholes(call, s, s.p.line(t), s.p.line(q), w, labels)
    if made >= 0:
        stated_checked(s, made, s.answer)
    return made


def _shares(call: RuleCall, mut s: RuleStatement, t: Int, q: Int, w: Int) raises -> Int:
    var wrong = s.p.compare(RULE_NE, t, q)
    var each: Int
    if call.name == "metrics.hamming_loss":
        each = s.p.line(s.mean(wrong, [1]))
    else:
        each = s.p.line(s.p.largest(wrong, [1]))  # (a row of several labels is wrong when one of them is)
    if call.name == "metrics.accuracy_score":
        each = s.p.sub(s.constant(1.0), each)
    var total = s.total(s.p.mul(w, s.hold(each)))
    if call.name != "metrics.hamming_loss" and not call.truth("normalize", True):
        return total
    return s.p.div(total, s.total(w))


def _average_word(call: RuleCall) -> String:
    """`average`: the caller's word, "none" for None."""
    if call.name == "metrics.precision_recall_fscore_support":
        return call.text("average", String("none"))
    if call.named("average") and call.at("average") < 0:
        return String("none")
    return call.text("average", String("binary"))


def _score_ratio(call: RuleCall, mut s: RuleStatement, of: Tally, mut there: Int) raises -> Int:
    """The score of each class; `there`: 0 for a class that zero_division leaves out of an average."""
    var instead = 0.0
    if call.at("zero_division") >= 0 and not call.is_text("zero_division"):
        instead = call.real("zero_division", 0.0)
    var name = call.name.copy()
    if name == "metrics.precision_recall_fscore_support":
        name = String("metrics.precision_score") if call.output == 0 else String("metrics.recall_score")
        if call.output == 2:
            name = String("metrics.fbeta_score")
    var above = of.hits
    var below: Int
    var idle: Int
    if name == "metrics.precision_score":
        below = of.told
        idle = of.idle_told
    elif name == "metrics.recall_score":
        below = of.own
        idle = of.idle_own
    else:
        idle = s.p.add(of.idle_own, of.idle_told)
        if name == "metrics.jaccard_score":
            below = s.p.sub(s.p.add(of.own, of.told), of.hits)
        else:
            var beta = 1.0 if name == "metrics.f1_score" else call.real("beta", 1.0)
            above = s.p.scale(of.hits, Float32(1.0 + beta * beta))
            below = s.p.add(s.p.scale(of.own, Float32(beta * beta)), of.told)
    if instead != instead:  # (NaN: the class is no part of an average)
        there = s.hold(s.formula(String("gt(d,0)"), [String("d")], [below]))
        return share_of(s, above, below, idle, 0.0)
    there = s.p.full(s.p.dims(below), Float32(1))
    return share_of(s, above, below, idle, instead)


def _averaged(mut s: RuleStatement, each: Int, weights: Int) raises -> Int:
    return s.p.div(s.total(s.p.mul(each, weights)), s.total(weights))


def _ratios_of_columns(call: RuleCall, mut s: RuleStatement, a: Int, b: Int, w: Int) raises -> Int:
    var both = s.p.mul(a, b)
    var there = -1
    if _average_word(call) == "samples":
        if call.output > 2:
            return -1
        # (a row's own counts are whole numbers: no weight is in them, and none can vanish)
        var none = s.p.full([s.p.dim(a, 0)], Float32(0))
        var rows = Tally(s.p.line(s.p.sum(both, [1])), s.p.line(s.p.sum(a, [1])), s.p.line(s.p.sum(b, [1])), none, none)
        var each = _score_ratio(call, s, rows, there)
        return _averaged(s, each, s.p.mul(w, there))
    var column = _column(s, w)
    var idle = weights_idle(s, column)
    var of = Tally(s.p.line(s.p.sum(s.p.mul(both, column), [0])), s.p.line(s.p.sum(s.p.mul(a, column), [0])),
                   s.p.line(s.p.sum(s.p.mul(b, column), [0])), s.p.line(s.p.sum(s.p.mul(a, idle), [0])),
                   s.p.line(s.p.sum(s.p.mul(b, idle), [0])))
    var live = s.p.full([s.p.dim(a, 1)], Float32(1))
    return _over_classes(call, s, of, live)


def _ratios(call: RuleCall, mut s: RuleStatement, t: Int, q: Int, w: Int, labels: Int) raises -> Int:
    if _average_word(call) != "binary":
        var c = classed(s, t, q, labels)
        var of = _tally(s, c, w, False)
        return _over_classes(call, s, of, c.live)
    if call.is_text("pos_label") or call.output > 2:
        return -1
    var positive = s.constant(call.real("pos_label", 1.0))
    var a = s.hold(s.p.compare(RULE_EQ, t, positive))
    var b = s.hold(s.p.compare(RULE_EQ, q, positive))
    var idle = weights_idle(s, w)
    var of = Tally(s.total(s.p.mul(w, s.p.mul(a, b))), s.total(s.p.mul(w, a)), s.total(s.p.mul(w, b)),
                   s.total(s.p.mul(idle, a)), s.total(s.p.mul(idle, b)))
    var there = -1
    return _score_ratio(call, s, of, there)


def _over_classes(call: RuleCall, mut s: RuleStatement, mut of: Tally, live: Int) raises -> Int:
    """The classes' scores, or their average; `live`: the classes that are there."""
    var average = _average_word(call)
    var there = -1
    if average == "none":
        var k = call.out_shape.count()
        if k > s.p.dim(of.hits, 0):
            return -1
        of.first(s, k)
        if call.name == "metrics.precision_recall_fscore_support" and call.output == 3:
            return of.own
        return _score_ratio(call, s, of, there)
    if call.output > 2:
        return -1
    if average == "micro":
        of.together(s)
        return _score_ratio(call, s, of, there)
    if average != "macro" and average != "weighted":
        return -1
    var each = _score_ratio(call, s, of, there)
    return _averaged(s, each, s.p.mul(live if average == "macro" else of.own, there))


def _tables(call: RuleCall, mut s: RuleStatement, t: Int, q: Int, w: Int, labels: Int) raises -> Int:
    var n = s.p.dim(t, 0)
    var k = call.out_shape.d[0]
    var c = classed(s, t, q, labels)
    if k > c.bins:
        return -1
    if call.name == "metrics.multilabel_confusion_matrix":
        var of = _tally(s, c, w, False)
        of.first(s, k)
        return _four(s, of, s.total(w), k)
    if call.out_shape.ndim != 2:
        return -1
    var both = s.p.mul(c.in_own, c.in_told)
    var table = _add_at(s.p, [k, k], [c.own, c.told], [n], s.p.mul(w, both))
    var by = call.text("normalize", String("none"))
    if by == "none":
        return table
    var axes: List[Int] = [0, 1]
    if by == "true":
        axes = [1]
    elif by == "pred":
        axes = [0]
    var idle = _add_at(s.p, [k, k], [c.own, c.told], [n], s.p.mul(weights_idle(s, w), both))
    return share_of(s, table, s.p.sum(table, axes), s.p.sum(idle, axes), 0.0)


def _tables_of_columns(call: RuleCall, mut s: RuleStatement, a: Int, b: Int, w: Int) raises -> Int:
    var rows = call.truth("samplewise", False)
    var axes: List[Int] = [1] if rows else [0]
    var k = s.p.dim(a, 0) if rows else s.p.dim(a, 1)
    var whole = s.p.scale(w, Float32(s.p.dim(a, 1))) if rows else s.total(w)
    var column = _column(s, w)
    var none = s.p.full([k], Float32(0))
    var of = Tally(s.p.line(s.p.sum(s.p.mul(s.p.mul(a, b), column), axes)), s.p.line(s.p.sum(s.p.mul(a, column), axes)),
                   s.p.line(s.p.sum(s.p.mul(b, column), axes)), none, none)
    return _four(s, of, whole, k)


def _four(mut s: RuleStatement, of: Tally, whole: Int, k: Int) raises -> Int:
    """((tn, fp), (fn, tp)) of each class."""
    var false_told = s.p.sub(of.told, of.hits)
    var missed = s.p.sub(of.own, of.hits)
    var neither = s.p.sub(s.p.sub(whole, of.own), false_told)
    return s.p.reshape(s.p.join([_column(s, neither), _column(s, false_told), _column(s, missed), _column(s, of.hits)], 1), [k, 2, 2])


def _wholes(call: RuleCall, mut s: RuleStatement, t: Int, q: Int, w: Int, labels: Int) raises -> Int:
    """The scores of the whole table of classes."""
    var c = classed(s, t, q, labels)
    if c.bins < 2:
        return -1
    var of = _tally(s, c, w, True)
    if call.name == "metrics.balanced_accuracy_score":
        var there = s.hold(s.formula(String("gt(d,0)"), [String("d")], [of.own]))
        var count = s.total(there)
        var score = s.p.div(s.total(share_of(s, of.hits, of.own, of.idle_own, 0.0)), count)
        if not call.truth("adjusted", False):
            return score
        return s.formula(String("(b-1/k)/(1-1/k)"), [String("b"), String("k")], [score, count])
    if call.name == "metrics.class_likelihood_ratios":
        if call.output > 1:
            return -1
        var text = String("(p/P)/((N-n)/N)") if call.output == 0 else String("((P-p)/P)/(n/N)")
        return s.formula(text, [String("p"), String("n"), String("P"), String("N")],
                         [s.p.narrow(of.hits, 0, 1, 1), s.p.narrow(of.hits, 0, 0, 1), s.p.narrow(of.own, 0, 1, 1),
                          s.p.narrow(of.own, 0, 0, 1)])
    var both = s.p.mul(w, s.p.mul(c.in_own, c.in_told))
    var whole = s.total(both)
    var a = s.p.div(of.own, whole)  # (shares: a square of float32 sums would leave its digits)
    var b = s.p.div(of.told, whole)
    var met = s.p.div(s.total(of.hits), whole)
    if call.name == "metrics.matthews_corrcoef":
        var by_chance = s.total(s.p.mul(a, b))
        var spread = s.p.mul(s.p.sub(s.constant(1.0), s.total(s.p.mul(a, a))), s.p.sub(s.constant(1.0), s.total(s.p.mul(b, b))))
        s.refuse(s.formula(String("le(v,0.000001)*z"), [String("v"), String("z")], [spread, s.p.worst(weights_idle(s, w))]),
                 String("one of the arrays holds one class where the weights are not 0"))
        return s.formula(String("where(gt(v,0.000001),(m-c)/sqrt(where(gt(v,0.000001),v,1)),0)"),
                         [String("m"), String("c"), String("v")], [met, by_chance, spread])
    # Cohen's kappa
    var by = call.text("weights", String("none"))
    if by == "none":
        return s.formula(String("1-(1-m)/(1-c)"), [String("m"), String("c")], [met, s.total(s.p.mul(a, b))])
    var apart = s.hold(s.p.sub(c.own, c.told))
    if by == "linear":
        var seen = s.p.div(s.total(s.p.mul(both, s.p.abs(apart))), whole)
        # sum_ij |i - j| a_i b_j: over the steps from a class to the next that is there, the weight on either side
        var steps = s.p.pad(s.p.narrow(c.live, 0, 1, c.bins - 1), 0, 0, 1)
        var across = s.formula(String("l*(a*(1-b)+b*(1-a))"), [String("a"), String("b"), String("l")],
                               [_running(s, a, 0, False), _running(s, b, 0, False), steps])
        return s.p.sub(s.constant(1.0), s.p.div(seen, s.total(across)))
    var seen = s.p.div(s.total(s.p.mul(both, s.p.mul(apart, apart))), whole)
    var numbers = _counting(s.p, c.bins)
    var squares = s.p.mul(numbers, numbers)
    var cross = s.p.mul(s.total(s.p.mul(a, numbers)), s.total(s.p.mul(b, numbers)))
    var expected = s.p.sub(s.p.add(s.total(s.p.mul(a, squares)), s.total(s.p.mul(b, squares))), s.p.scale(cross, Float32(2)))
    return s.p.sub(s.constant(1.0), s.p.div(seen, expected))
