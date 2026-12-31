# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT A CLUSTERING ANSWERS IN NUMBERS, WITH THE CLUSTERS STANDING (lane w1249, 2026-12-31; docs/plans/SCIENTIFIC_COMPOSITION.md parts (d)
and (f)), one statement for the functions (cluster/rule_rows_cluster.mojo) and for the classes of the same bodies
(cluster/rule_rows_clusterers.mojo). Which row is whose is a choice, constant between two distances' ties; the numbers beside the labels are
formulas of the rows x and their weights w:

  cluster.k_means             a centre c_l = sum w x / sum w of its rows; the inertia sum w |x - c|^2
  cluster.vq.kmeans2          the centres the same way, of the labels it answers
  cluster.vq.kmeans           the codes the same way, of each observation's nearest one
  cluster.vq.vq               the distance |x - code| of the observation's nearest code
  cluster.mean_shift, MeanShift.cluster_centers_     a centre is the mean of the rows within the bandwidth of it
  cluster.compute_optics_graph, OPTICS               the core distance: a row's distance to its min_samples-th nearest, itself among them;
                                                     the reachability of a row: the greater of its predecessor's core distance and their
                                                     distance (a row without a predecessor: infinity, constant)

At a clustering's fixed point the centres are the means of their rows and no further term: the labels do not move with them. REFUSED, in
words, where they are not (an iteration that stopped before): the formula does not give the answer again in float32.

CARE: once per node, output and set of shapes; no loop over rows. mean_shift and the density graph measure every pair they need, at most
67,108,864 numbers. State: none. Unsafe memory operations: none."""
from autograd.function_rule_apart import apart_rows, apart_table, rows_at
from autograd.function_rule_kit import RuleCall, RULE_GE, RULE_LE, rule_mark
from autograd.function_rule_rows import _ranked
from autograd.function_rule_state import RuleStatement, STATED_WHOLE, stated_checked
from autograd.function_rule_steps import _add_at
from autograd.function_rules_expr import rule_row

comptime GROUPS_RULE = 22342

comptime GROUP_NAMES: StaticString = """
cluster.k_means,cluster.vq.kmeans,cluster.vq.kmeans2,cluster.vq.vq,cluster.mean_shift,cluster.compute_optics_graph
"""


def groups_find(name: String) raises -> Int:
    """The rule of function `name`, -1 for a function without one here."""
    var row = String("")
    return GROUPS_RULE if rule_row(GROUP_NAMES, name, row) >= 0 else -1


def groups_words(name: String) raises -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if groups_find(name) < 0:
        return String("")
    var stands = String(": which row is in which group is a choice, held constant")
    if name == "cluster.k_means":
        return String(". Its rule serves X and sample_weight, the centers and the inertia") + stands
    if name == "cluster.vq.vq":
        return String(". Its rule serves obs and code_book, the distances") + stands
    if name == "cluster.vq.kmeans":
        return String(". Its rule serves obs, the codes (of the distortion, take vq.vq of them)") + stands
    if name == "cluster.vq.kmeans2":
        return String(". Its rule serves data, the codes") + stands
    if name == "cluster.mean_shift":
        return String(". Its rule serves X, the centers") + stands
    return String(". Its rule serves X, the core distances and the reachability") + stands


def groups_outputs(call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]) raises:
    """The labels, codes or predecessors that the call itself answered."""
    var data = call.array("obs") if call.name.startswith("cluster.vq.") else call.array("X")
    if call.name == "cluster.vq.kmeans2":
        data = call.array("data")
    if data < 0 or call.in_shapes[data].ndim < 1:
        return
    var n = call.in_shapes[data].d[0]
    if call.name == "cluster.k_means" and (call.output == 0 or call.output == 2):
        outputs.append(STATED_WHOLE + 1)
        dims.append([n])
    elif call.name == "cluster.vq.kmeans2" and call.output == 0:
        outputs.append(STATED_WHOLE + 1)
        dims.append([n])
    elif call.name == "cluster.vq.vq" and call.output == 1:
        outputs.append(STATED_WHOLE)
        dims.append([n])
    elif call.name == "cluster.compute_optics_graph" and call.output == 2:
        outputs.append(STATED_WHOLE + 3)
        dims.append([n])


def _rows_of(mut s: RuleStatement, v: Int) raises -> Int:
    """Observations of one feature, given as a line, as a column."""
    return s.p.reshape(v, [s.p.dim(v, 0), 1]) if s.p.rank(v) == 1 else v


def _means(mut s: RuleStatement, x: Int, w: Int, labels: Int, k: Int) raises -> Int:
    """(k, d): the weighted mean of the rows of each label."""
    var n = s.p.dim(x, 0)
    var column = s.p.reshape(w, [n, 1])
    var at = s.p.line(labels)
    var above = _add_at(s.p, [k, s.p.dim(x, 1)], [at], [n], s.p.mul(x, column))
    return s.p.div(above, _add_at(s.p, [k, 1], [at], [n], column))


def groups_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The function's formula for the output asked for, -1 where these arguments have none here."""
    if call.complex:
        return -1
    var made = -1
    if call.name == "cluster.k_means":
        var x = s.arg(String("X"))
        if x < 0 or s.p.rank(x) != 2 or len(s.others) != 1:
            return -1
        var n = s.p.dim(x, 0)
        var w = s.arg(String("sample_weight"))
        if w < 0:
            w = s.p.full([n], Float32(1))
        var k = call.whole("n_clusters", 8)
        var centres = _means(s, x, w, s.others[0], k)
        made = centres
        if call.output == 2:
            var off = s.p.sub(x, rows_at(s, centres, s.others[0]))
            made = s.total(s.p.mul(s.p.line(s.p.sum(s.p.mul(off, off), [1])), w))
    elif call.name.startswith("cluster.vq."):
        made = _codes(call, s)
    else:
        var x = s.arg(String("X"))
        if x < 0 or s.p.rank(x) != 2:
            return -1
        if call.name == "cluster.mean_shift":
            return shifted_state(call, s, x) if call.output == 0 else -1
        return dense_state(call, s, x, s.others[0] if len(s.others) > 0 else -1, call.output == 2) if call.output > 0 else -1
    if made >= 0:
        stated_checked(s, made, s.answer)
    return made


def _codes(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The vector quantizers of cluster.vq."""
    if call.name == "cluster.vq.vq":
        var x = s.arg(String("obs"))
        var book = s.arg(String("code_book"))
        if x < 0 or book < 0 or len(s.others) != 1:
            return -1
        var codes = rows_at(s, _rows_of(s, book), s.others[0])
        return apart_rows(s, _rows_of(s, x), codes, String("euclidean"), 2.0)
    if call.name == "cluster.vq.kmeans2":
        var x = s.arg(String("data"))
        if x < 0 or len(s.others) != 1 or s.wants(String("k")):
            return -1
        x = _rows_of(s, x)
        return _means(s, x, s.p.full([s.p.dim(x, 0)], Float32(1)), s.others[0], call.out_shape.d[0])
    # kmeans answers no labels: they are the nearest of its own codes
    var x = s.arg(String("obs"))
    if x < 0 or s.wants(String("k_or_guess")):
        return -1
    x = _rows_of(s, x)
    if call.output != 0:
        return -1  # (the distortion of the step before the last: vq.vq of the codes is its node)
    var k = call.out_shape.d[0]
    var book = s.hold(s.p.reshape(s.answer, [k, s.p.dim(x, 1)]))
    var far = apart_table(s, s.hold(x), book, String("sqeuclidean"), 2.0)
    if far < 0:
        return -1
    return _means(s, x, s.p.full([s.p.dim(x, 0)], Float32(1)), s.p.narrow(s.places(far, False), 1, 0, 1), k)


# ================================================================================================ shared with the classes
def shifted_state(call: RuleCall, mut s: RuleStatement, x: Int) raises -> Int:
    """The centres of a mean shift: each the mean of the rows within the bandwidth of it."""
    var k = call.out_shape.d[0]
    var d = s.p.dim(x, 1)
    if call.out_shape.ndim != 2 or call.out_shape.d[1] != d:
        return -1
    var width: Int
    if call.at("bandwidth") >= 0:
        width = s.constant(call.real("bandwidth", 1.0))
    else:
        width = s.p.call(String("cluster.estimate_bandwidth"), [s.hold(x)], rule_mark(String("X"), 0), [1])
    var centres = s.hold(s.p.reshape(s.answer, [k, d]))
    var far = apart_table(s, centres, s.hold(x), String("euclidean"), 2.0)
    if far < 0:
        return -1
    var inside = s.hold(s.p.compare(RULE_LE, far, width))
    var made = s.p.div(s.p.matmul(inside, x), s.p.sum(inside, [1]))
    stated_checked(s, made, centres, "0.0001")
    return made


def dense_state(call: RuleCall, mut s: RuleStatement, x: Int, before: Int, reached: Bool) raises -> Int:
    """The core distances of the density graph, or (`reached`) the reachabilities, `before` each row's predecessor, -1 for none."""
    var n = s.p.dim(x, 0)
    var least = call.real("min_samples", 5.0)
    var k = Int(least)
    if least <= 1.0:
        k = max(2, Int(least * Float64(n)))
    if k < 1 or k > n or call.at("metric_params") >= 0:
        return -1
    var metric = call.text("metric", String("minkowski"))
    var p = call.real("p", 2.0)
    var all = apart_table(s, x, x, metric, p)
    if all < 0:
        return -1
    var core = s.p.line(_ranked(s, all, k))
    # (a core distance above max_eps is no core point's: infinite, and constant)
    s.loose = True
    var known = s.hold(s.p.line(s.answer))
    var none = s.p.full([1], Float32(0))
    var there = s.hold(s.formula(String("lt(abs(a),1e38)"), [String("a")], [known]))
    var made = core
    if reached:
        if before < 0:
            return -1
        var from_row = s.hold(s.p.compare(RULE_GE, s.p.line(before), none))
        var at = s.hold(s.p.mul(s.p.line(before), from_row))
        var far = apart_rows(s, x, rows_at(s, x, at), metric, p)
        made = s.most_of(rows_at(s, core, at), far)
        there = s.hold(s.p.mul(there, from_row))
    var finite = s.p.pick(there, made, none)
    stated_checked(s, finite, s.p.pick(there, known, none))
    return s.p.pick(there, made, known)
