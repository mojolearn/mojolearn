# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRADIENTS OF THE TIME SERIES FITS, and of the votes of neighbours, each as the function's own formula (autograd/
function_rule_state.mojo). docs/families/tsml.md derives each.

K-MEANS. Between two changes of the labels a fitted center is the barycenter of its own series. So the statement is one more move of every
center from where it ended, its series weighed 1 and the others 0: for 'euclidean' their mean, written out; for 'dtw' and 'softdtw' the
barycenter function itself with one iteration, whose own rule (the best alignments held; the implicit function theorem,
tsml/center_adjoint.mojo) carries the gradient. The move must answer the center it began from, or the fit has not settled and is refused.
The inertia is least at the centers, so it moves with the series alone, the centers held.

LEARNED SHAPELETS. The fit goes down the gradient of

    L = the mean cross-entropy of the softmax of D W + b + ridge |W|^2,     D(n, k) the distance of series n to shapelet k,

and where it ends, if it ended, the gradient F(z, X) of L in z = (the shapelets, W, b) is 0. The answer is one Newton step from there with
dF/dz held, z - (dF/dz)^-1 F(z, X), which is z at a solution and moves with X as the solution does (autograd/
function_rule_implicit.mojo, as decomposition/rules_topics.mojo writes it). D is taken at the windows the shapelets stand on, which stand
still between two jumps. A number added to every class' weight of one shapelet, or to every intercept, changes no share: along those
directions dF/dz is 0. The fit begins at weights of 0 and its steps keep their sums over the classes at 0, so that sum is added to F: it
is 0 at the solution and makes the system regular.

REFUSED IN WORDS: a fit whose Newton step still moves a number by more than 2 % of it and 0.01 (not settled, or at no least point); a
system float32 cannot solve; shapelets of several lengths (the padding is no number); a cluster without a series; a neighbour at the
distance 0, which takes the whole vote. NO RULE: more than 64 learnt numbers (a pass of the deriver and a row of the system each).

CARE: once per node, output and set of shapes; loops over clusters and learnt numbers. State: none. Unsafe memory operations: none."""
from autograd.function_rule_implicit import implicit_clean, implicit_hessian, implicit_solve, implicit_unsolved
from autograd.function_rule_kit import RULE_EQ, RULE_LE, RuleCall
from autograd.function_rule_state import RuleStatement, STATED_WHOLE, stated_checked_by_size
from autograd.function_rule_steps import _counting, _index
from autograd.rule_door import RuleAsk, rule_record_names, rule_record_outs
from core.member_schema_types import SCHEMA_VALUE_INT, SchemaValue
from core.result_store import result_at
from tsml.rule_steps_tsml import as_sets, metric_values, sets_apart

comptime _MOST_LEARNT = 64
#: the extents of what was learnt in one number: the shapelets, their length, the classes, _FIELD bits each
comptime _FIELD = 20


def fits_constants(name: String, mut names: List[String]):
    """Where an iteration begins: its end does not depend on it."""
    if name == "tsml.time_series_kmeans_fit":
        names.append(String("init_centers"))
    elif name == "tsml.learning_shapelets_fit":
        names.append(String("init_shapelets"))


# ---------------------------------------------------------------- the clusters


def fits_outputs(call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]) raises:
    if call.name != "tsml.time_series_kmeans_fit" or (call.output != 0 and call.output != 2):
        return
    ref x = call.in_shapes[call.array("X")]
    if x.ndim < 2:
        return
    if call.output == 2:
        outputs.append(0)
        dims.append([call.whole("n_clusters", 3), x.d[1], x.d[2] if x.ndim == 3 else 1])
    outputs.append(STATED_WHOLE + 1)
    dims.append([x.d[0]])


def fits_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    if call.name == "tsml.kneighbors_time_series_fit":  # (X itself, as a set)
        return as_sets(s, s.arg(String("X"))) if call.output == 0 else -1
    if call.name == "tsml.kneighbors_time_series_predict_proba":
        return _votes(call, s)
    if (call.output != 0 and call.output != 2) or s.p.rank(s.arg(String("X"))) < 2:
        return -1
    var x = as_sets(s, s.arg(String("X")))
    var metric = call.text("metric", String("euclidean"))
    var centers = s.answer if call.output == 0 else s.others[0]
    var labels = s.others[len(s.others) - 1]
    var moved = settled_centers(call, s, x, centers, labels, metric)
    return moved if call.output == 0 else settled_inertia(call, s, x, centers, labels, metric)


def settled_centers(call: RuleCall, mut s: RuleStatement, x: Int, centers: Int, labels_: Int, metric: String) raises -> Int:
    """The centers (k, times, d) of a k-means of the sets x, which ended at `centers` with the labels `labels_`: one more move (module
    note), refused where it is another center."""
    var n = s.p.dim(x, 0)
    var times = s.p.dim(x, 1)
    var d = s.p.dim(x, 2)
    var k = s.p.dim(centers, 0)
    var labels = s.p.reshape(labels_, [1, n])
    var own = s.hold(s.p.compare(RULE_EQ, s.p.reshape(_counting(s.p, k), [k, 1]), labels))  # (k, n): 1 where the series is the cluster's
    var counts = s.p.sum(own, [1])
    s.refuse(s.p.compare(RULE_EQ, counts, s.p.number(counts, Float32(0))), String("a cluster has no series: its center stays where it was"))
    var moved: Int
    if metric == "euclidean":
        var sums = s.p.matmul(own, s.p.reshape(x, [n, times * d]))
        moved = s.p.reshape(s.p.div(sums, counts), [k, times, d])
    else:
        var soft = metric == "softdtw"
        var keys: List[String] = [String("max_iter")]
        var values = List[SchemaValue]()
        values.append(SchemaValue(SCHEMA_VALUE_INT, 0.0, Int64(1), String("")))
        metric_values(call, metric, keys, values)
        var arrays: List[String] = [String("X"), String("weights"), String("init") if soft else String("init_barycenter")]
        var name = String("tsml.softdtw_barycenter") if soft else String("tsml.dtw_barycenter_averaging")
        var parts = List[Int]()
        for c in range(k):  # small-loop(the clusters)
            var weights = s.p.reshape(s.p.narrow(own, 0, c, 1), [n])
            var start = s.hold(s.p.reshape(s.p.narrow(centers, 0, c, 1), [times, d]))
            var part = s.call_with(name, arrays, [x, weights, start], keys, values, [times, d])
            parts.append(s.p.reshape(part, [1, times, d]))
        moved = s.p.join(parts, 0)
    stated_checked_by_size(s, moved, centers)
    return moved


def settled_inertia(call: RuleCall, mut s: RuleStatement, x: Int, centers: Int, labels: Int, metric: String) raises -> Int:
    """The mean of the series' squared distances to their centers, which stand still at their least (module note)."""
    var n = s.p.dim(x, 0)
    var apart = sets_apart(call, s, x, s.hold(centers), metric)
    var near = s.picked(apart, s.hold(s.p.reshape(labels, [n, 1])))
    if metric != "softdtw":
        near = s.p.mul(near, near)
    return s.mean(near, [0, 1])


def _votes(call: RuleCall, mut s: RuleStatement) raises -> Int:
    return votes_by_distance(call, s, as_sets(s, s.arg(String("X"))), as_sets(s, s.arg(String("X_fit_"))), s.arg(String("y_fit_")))


def votes_by_distance(call: RuleCall, mut s: RuleStatement, x: Int, fitted: Int, labels: Int) raises -> Int:
    """The shares of neighbours that weigh 1 / their distance; which neighbours they are stands still between two jumps. -1 for equal
    votes."""
    if call.text("weights", String("uniform")) != "distance":
        return -1
    var n = s.p.dim(x, 0)
    var k = call.whole("n_neighbors", 5)
    var classes = call.out_shape.d[1]
    var apart = sets_apart(call, s, x, fitted, call.text("metric", String("dtw")))
    var places = s.hold(s.p.narrow(s.places(s.hold(apart), False), 1, 0, k))
    var near = s.picked(apart, places)
    s.refuse(s.p.compare(RULE_LE, s.hold(near), s.p.number(near, Float32(0))),
             String("a neighbour is at the distance 0 and has the whole vote, which it loses with the least distance"))
    var codes = _index(s.p, s.p.line(labels), [places], [n, k])
    var own = s.hold(s.p.compare(RULE_EQ, s.p.reshape(codes, [n, k, 1]), s.p.reshape(_counting(s.p, classes), [1, 1, classes])))
    var weights = s.p.reshape(s.p.reciprocal(near), [n, k, 1])
    var made = s.p.div(s.p.sum(s.p.mul(weights, own), [1]), s.p.sum(weights, [1]))
    var answer = s.answer
    stated_checked_by_size(s, made, answer)
    return made


# ---------------------------------------------------------------- learned shapelets


def learnt_extent(ask: RuleAsk) raises -> Int:
    """How many shapelets a fit learnt, how long they are and how many classes there were, from the call's own record; 0: not said."""
    ref names = rule_record_names(ask)[]
    ref outs = rule_record_outs(ask)[]
    var made = 0
    for k in range(min(len(names), len(outs))):  # small-loop(the call's outputs)
        if outs[k].result == 0:
            continue
        ref field = result_at(outs[k].result)[].arrays[outs[k].field]
        if names[k] == "shapelets_" and field.rank == 3:
            made |= field.rows | (field.shape[1] << _FIELD)
        elif names[k] == "coef_" and field.rank == 2:
            made |= field.cols << (2 * _FIELD)
    return made


def _learnt(call: RuleCall, mut k: Int, mut length: Int, mut classes: Int, mut d: Int) -> Bool:
    """The extents of the fit, and whether the rule serves so many numbers."""
    var mask = (1 << _FIELD) - 1
    k = call.extent & mask
    length = (call.extent >> _FIELD) & mask
    classes = (call.extent >> (2 * _FIELD)) & mask
    ref x = call.in_shapes[call.array("X")]
    d = x.d[2] if x.ndim == 3 else 1
    return learnt_served(k, length, d, classes)


def learnt_served(k: Int, length: Int, d: Int, classes: Int) -> Bool:
    """Whether the rule of what was learnt serves so many numbers."""
    return k > 0 and length > 0 and d > 0 and classes > 1 and k * (length * d + classes) + classes <= _MOST_LEARNT


def learnt_outputs(call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]) raises:
    """The fit's other answers, in their order: the shapelets, the weights, the intercept, the classes."""
    var k = 0
    var length = 0
    var classes = 0
    var d = 0
    if not _learnt(call, k, length, classes, d):
        return
    if call.output != 0:
        outputs.append(0)
        dims.append([k, length, d])
    if call.output != 1:
        outputs.append(1)
        dims.append([k, classes])
    if call.output != 2:
        outputs.append(2)
        dims.append([classes])
    outputs.append(STATED_WHOLE + 3)
    dims.append([classes])


def learnt_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var k = 0
    var length = 0
    var classes = 0
    var d = 0
    if call.output == 3 or not _learnt(call, k, length, classes, d):
        return -1
    var x = as_sets(s, s.arg(String("X")))
    var n = s.p.dim(x, 0)
    var found = List[Int]()  # (the shapelets, the weights, the intercept)
    var at = 0
    for which in range(3):  # small-loop(the learnt arrays)
        if which == call.output:
            found.append(s.answer)
        else:
            found.append(s.others[at])
            at += 1
    var wanted = s.p.compare(RULE_EQ, s.p.reshape(s.arg(String("y")), [n, 1]), s.p.reshape(s.others[at], [1, classes]))
    return learnt_numbers(call, s, x, wanted, found, call.output, k, length, d, classes)


def learnt_numbers(call: RuleCall, mut s: RuleStatement, x: Int, wanted: Int, found: List[Int], which: Int, k: Int, length: Int, d: Int,
                   classes: Int) raises -> Int:
    """What a fit on the sets x learnt, `found` (the shapelets (k, length, d), the weights (k, classes), the intercept), as it moves with
    x: number `which` of the function's outputs (4: the loss), or -2 the three one after another as one row. `wanted`: (n, classes), 1 at
    each series' label."""
    var n = s.p.dim(x, 0)
    var ridge = call.real("weight_regularizer", 0.0)
    var ks = k * length * d
    var kw = k * classes
    var size = ks + kw + classes
    var z = s.hold(s.p.join([s.p.reshape(found[0], [1, ks]), s.p.reshape(found[1], [1, kw]), s.p.reshape(found[2], [1, classes])], 1))
    # the windows the shapelets stand on
    var called = s.p.call(String("tsml.shapelet_transform"), [s.hold(x), found[0]], String("\"X\": {\"@input\": 0}, \"shapelets\": {\"@input\": 1}"),
                          [n, k])
    var starts = s.p.reshape(s.p.values(s.p.output(called, 1, [n, k]), True), [n, k, 1])
    var along = s.p.add(starts, s.p.reshape(_counting(s.p, length), [1, 1, length]))
    var rows = s.p.add(s.p.reshape(_counting(s.p, n), [n, 1, 1]), s.p.full([n, k, length], Float32(0)))
    var windows = _index(s.p, x, [rows, along], [n, k, length])  # (n, k, length, d)
    var loss = 0
    var slope = _slope(s, z, windows, wanted, k, length, d, classes, ridge, loss)
    var system = s.hold(implicit_hessian(s, slope, z, 1, size, -1, -1))
    if s.side == 1:  # (the guard's program: no value that is no number, the identity where float32 cannot solve it)
        var flags = List[Int]()
        system = implicit_clean(s, system, flags)
        var unsolved = implicit_unsolved(s.p, system, size, size)
        s.refuse(s.p.add(flags[0], unsolved), String("the second derivative of the loss cannot be solved in float32: the fit is at no least "
                                                     + "point of it (shapelets of several lengths, classes that a line parts without a "
                                                     + "weight_regularizer)"))
        system = s.p.pick(s.p.reshape(unsolved, [1, 1]), s.p.pattern(size, RULE_EQ), system)
    var step = s.p.reshape(implicit_solve(s.p, system, s.p.reshape(slope, [size, 1]), size, 1), [1, size])
    s.refuse(s.formula(String("gt(abs(m),0.02*abs(v)+0.01)"), [String("m"), String("v")], [s.hold(step), z]),
             String("the fit did not settle: its steps still moved what it learnt (a larger max_iter or learning_rate, batch_size of all the "
                    + "series, a weight_regularizer)"))
    var made = s.p.sub(z, step)
    if which == -2:
        return made
    if which < 3:
        return learnt_part(s, made, which, k, length, d, classes)
    _ = _slope(s, made, windows, wanted, k, length, d, classes, ridge, loss)
    return loss


def learnt_part(mut s: RuleStatement, made: Int, which: Int, k: Int, length: Int, d: Int, classes: Int) raises -> Int:
    """Of the row of everything learnt the shapelets (0), the weights (1) or the intercept (2)."""
    var ks = k * length * d
    if which == 0:
        return s.p.reshape(s.p.narrow(made, 1, 0, ks), [k, length, d])
    if which == 1:
        return s.p.reshape(s.p.narrow(made, 1, ks, k * classes), [k, classes])
    return s.p.reshape(s.p.narrow(made, 1, ks + k * classes, classes), [classes])


def _slope(mut s: RuleStatement, z: Int, windows: Int, wanted: Int, k: Int, length: Int, d: Int, classes: Int, ridge: Float64,
           mut loss: Int) raises -> Int:
    """F(z, X) as one row of numbers (module note), and into `loss` the mean cross-entropy at z."""
    var n = s.p.dim(windows, 0)
    var ks = k * length * d
    var kw = k * classes
    var shapelets = s.p.reshape(s.p.narrow(z, 1, 0, ks), [1, k, length, d])
    var weights = s.p.reshape(s.p.narrow(z, 1, ks, kw), [k, classes])
    var intercept = s.p.narrow(z, 1, ks + kw, classes)
    var gaps = s.p.sub(shapelets, windows)
    var apart = s.p.reshape(s.p.scale(s.p.sum(s.p.mul(gaps, gaps), [2, 3]), Float32(1.0 / Float64(length))), [n, k])
    var scores = s.p.add(s.p.matmul(apart, weights), intercept)
    var top = s.hold(s.p.largest(scores, [1]))
    var parts = s.exp(s.p.sub(scores, top))
    var whole = s.p.sum(parts, [1])
    var shares = s.p.div(parts, whole)
    var logs = s.p.sub(s.p.add(s.log(whole), top), scores)
    loss = s.p.reshape(s.mean(s.p.sum(s.p.mul(logs, wanted), [1]), [0]), [1])
    var errors = s.p.scale(s.p.sub(shares, wanted), Float32(1.0 / Float64(n)))
    var of_weights = s.p.add(s.p.matmul(s.p.transpose(apart), errors), s.p.sum(weights, [1]))
    if ridge > 0.0:
        of_weights = s.p.add(of_weights, s.p.scale(weights, Float32(2.0 * ridge)))
    var of_intercept = s.p.add(s.p.sum(errors, [0]), s.p.sum(intercept, [1]))
    var by = s.p.reshape(s.p.matmul(errors, s.p.transpose(weights)), [n, k, 1, 1])
    var of_shapelets = s.p.scale(s.p.sum(s.p.mul(by, gaps), [0]), Float32(2.0 / Float64(length)))
    return s.p.join([s.p.reshape(of_shapelets, [1, ks]), s.p.reshape(of_weights, [1, kw]), s.p.reshape(of_intercept, [1, classes])], 1)
