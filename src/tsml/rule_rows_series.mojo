# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RULE ROWS OF THE TIME SERIES ESTIMATORS (lanes w1393 and w1403; AGENTS.md "Where a body lives"; autograd/rule_door.mojo THE RULE
INTERFACE): `rule_rows_series(operation, ask, made)`, as autograd/member_family.mojo asks a family of classes (A LINE: the methods | the
form | the fitted attribute | the parameters | the statement's word).

A method's mathematics is a function's, whose rule's formula (tsml/rules_tsml_fits.mojo, tsml/rule_steps_tsml.mojo) is called here with
the fitted arrays read from the state:

  apart     TimeSeriesKMeans.transform: the distances of X to the fitted centers under the estimator's metric
  settled   TimeSeriesKMeans.cluster_centers_ and inertia_, in the series of the fit
  refitted  TimeSeriesKMeans.fit_transform: the fit again by its function, and the distances to its centers
  near      KNeighborsTimeSeriesClassifier.kneighbors: the distances, at the places the call found
  votes     KNeighborsTimeSeriesClassifier.predict_proba with weights='distance'
  rows      KNeighborsTimeSeriesClassifier.X_fit_: the series of the fit themselves
  learned   LearningShapelets.predict_proba: the softmax of the shapelets' distances times the weights
  learnt    LearningShapelets' shapelets_, coef_, intercept_ and loss_, in the series of the fit
  biases    MiniRocket.biases_, MultiRocket.biases_ and biases_diff_, in the series of the fit
  kernels   Rocket.transform, MultiRocket.transform: the function's own adjoint (rocket_vjp, multi_rocket_vjp), with the state's kernels
  drawn     Rocket.fit_transform, MultiRocket.fit_transform: the fit again by its function, and its transform

THROUGH THE FIT. Where the state was fitted on a tensor that requires a gradient, the centers, the fitted series, the learnt numbers and
the biases move with it, by the same formulas. Rocket's kernels are drawn by the shape of the series alone and do not.

WHAT A RULE KNOWS BEFORE IT RUNS: the sizes of the fitted arrays, by the state's `_extents` (three numbers a field in the order of the
fit: tsml/tsml_member.mojo TM_SHAPES).

WHICH UNIT COMPILES IT: `tsml`. The single library calls it from autograd/rule_rows.mojo.

CARE: as the door's note says of each operation; a recorded call reads the fitted arrays its line names once each. State: none. Unsafe
memory operations: none."""
from autograd.function_rule_kit import RULE_EQ, RuleBuild, RuleCall
from autograd.function_rule_rows import _row, row_places
from autograd.function_rule_state import RuleStatement, stated_checked_by_size, stated_close, stated_open
from autograd.function_rule_steps import _counting
from autograd.member_family import (
    MEMBER_FIRST, MEMBER_FIT_ROWS, MEMBER_FIT_TARGET, MEMBER_WIDTH, MemberFamily, member_fit_tensors, member_rows_of,
)
from autograd.member_rule_kit import member_read, member_setting_refuse
from autograd.rule_door import RULE_FIT_X, RuleAsk, RuleMade
from core.member_schema_types import SchemaValue
from tsml.rule_steps_tsml import as_sets, learned_shares, own_value, pulled_by, sets_apart
from tsml.rules_tsml_fits import learnt_numbers, learnt_part, learnt_served, settled_centers, settled_inertia, votes_by_distance
from tsml.words import MR_KERNELS, RK_LONGEST

comptime SERIES_LINES: StaticString = """
TimeSeriesKMeans.transform|stated||metric,gamma,global_constraint,sakoe_chiba_radius,itakura_max_slope,#whole _extents|apart
TimeSeriesKMeans.cluster_centers_,TimeSeriesKMeans.inertia_|fitted||metric,gamma,global_constraint,sakoe_chiba_radius,itakura_max_slope,#whole _extents|settled
TimeSeriesKMeans.fit_transform|stated||n_clusters,max_iter,tol,n_init,metric,max_iter_barycenter,random_state,init,gamma,global_constraint,sakoe_chiba_radius,itakura_max_slope|refitted
KNeighborsTimeSeriesClassifier.kneighbors|stated||metric,gamma,global_constraint,sakoe_chiba_radius,itakura_max_slope,#whole _extents|near
KNeighborsTimeSeriesClassifier.predict_proba|stated||n_neighbors,weights,metric,gamma,global_constraint,sakoe_chiba_radius,itakura_max_slope,#whole _extents|votes
KNeighborsTimeSeriesClassifier.X_fit_|fitted||metric|rows
LearningShapelets.predict_proba|stated||weight_regularizer,#whole _extents|learned
LearningShapelets.shapelets_,LearningShapelets.coef_,LearningShapelets.intercept_,LearningShapelets.loss_|fitted||weight_regularizer,#whole _extents|learnt
MiniRocket.biases_|fitted||num_kernels,max_dilations_per_kernel,random_state|biases
MultiRocket.biases_,MultiRocket.biases_diff_|fitted||num_kernels,max_dilations_per_kernel,normalise,random_state|biases
Rocket.transform|stated||num_kernels,normalise,random_state|kernels
MultiRocket.transform|stated||num_kernels,max_dilations_per_kernel,normalise,random_state|kernels
Rocket.fit_transform|stated||num_kernels,normalise,random_state|drawn
MultiRocket.fit_transform|stated||num_kernels,max_dilations_per_kernel,normalise,random_state|drawn
"""

#: the state's sizes among a rule's parameters
comptime _SIZES: StaticString = "#whole _extents"


# ---------------------------------------------------------------- what the node says


def _extent(call: RuleCall, field: Int, axis: Int) -> Int:
    """The extent of a field of the fit along an axis, 0 where it is not said."""
    var sizes = call.whole_list(String(_SIZES))
    var at = 3 * field + axis
    return sizes[at] if at < len(sizes) else 0


def _tensors(call: RuleCall) -> Int:
    """How many of the fit's tensors the node has (autograd/member_family.mojo `member_fit_tensors`)."""
    return member_fit_tensors(call.whole("@fit", 0))


def _fit_rows(call: RuleCall) -> Int:
    """The node's input that holds the series of the fit, -1: none."""
    var tensors = _tensors(call)
    return len(call.in_shapes) - tensors if tensors > 0 else -1


def _coordinates(call: RuleCall, at: Int) -> Int:
    """The coordinates of the sets that input `at` holds, 0 where it holds none."""
    ref x = call.in_shapes[at]
    if x.ndim < 2 or x.ndim > 3:
        return 0
    return x.d[2] if x.ndim == 3 else 1


# ---------------------------------------------------------------- the statements


def _reads_sets(call: RuleCall, name: String, mut names: List[String], mut dims: List[List[Int]]) -> Bool:
    """The fitted sets `name`, field 0 of the fit, of X's coordinates."""
    var x = call.array("X")
    var k = _extent(call, 0, 0)
    var times = _extent(call, 0, 1)
    var d = _extent(call, 0, 2)
    if k < 1 or times < 1 or d < 1 or (x >= 0 and _coordinates(call, x) != d):
        return False
    names.append(name.copy())
    dims.append([k, times, d])
    return True


def _reads(call: RuleCall, word: String, mut names: List[String], mut dims: List[List[Int]]) raises -> Bool:
    """What statement `word` reads of the state, in the order `_state` takes it."""
    var rows = _fit_rows(call)
    if word == "apart" or word == "settled":
        if not _reads_sets(call, String("cluster_centers_"), names, dims):
            return False
        if rows >= 0:
            names.append(String("#labels_"))
            dims.append([call.in_shapes[rows].d[0]])
        return word == "apart" or rows >= 0
    if word == "near" or word == "votes":
        if word == "near":
            if call.out_shape.ndim != 2:
                return False
            names.append(String("#@output 1"))
            dims.append(call.out_shape.dims())
        else:
            names.append(String("#y_fit_"))
            dims.append([call.in_shapes[rows].d[0] if rows >= 0 else _extent(call, 0, 0)])
        return True if rows >= 0 else _reads_sets(call, String("X_fit_"), names, dims)
    if word == "learned" or word == "learnt":
        if not _reads_sets(call, String("shapelets_"), names, dims):
            return False
        var k = _extent(call, 0, 0)
        var classes = _extent(call, 2, 0)
        names.append(String("coef_"))
        dims.append([k, classes])
        names.append(String("intercept_"))
        dims.append([classes])
        if word == "learned" and rows < 0:
            return True
        # (through the fit: its series and its labels, both tensors)
        return _tensors(call) > 1 and learnt_served(k, _extent(call, 0, 1), _extent(call, 0, 2), classes)
    return rows >= 0 or word == "drawn" or word == "refitted"


def _learnt_row(call: RuleCall, mut s: RuleStatement, which: Int) raises -> Int:
    """`learnt_numbers` of the state's fit, on the tensors it was given."""
    var x = as_sets(s, s.arg(String(MEMBER_FIT_ROWS)))
    var n = s.p.dim(x, 0)
    var k = s.p.dim(s.others[0], 0)
    var classes = s.p.dim(s.others[2], 0)
    var labels = s.p.values(s.arg(String(MEMBER_FIT_TARGET)), call.in_ids[call.array(String(MEMBER_FIT_TARGET))])
    var codes = s.p.reshape(row_places(s, _row(s, labels)), [n, 1])
    var wanted = s.p.compare(RULE_EQ, codes, s.p.reshape(_counting(s.p, classes), [1, classes]))
    var found: List[Int] = [s.others[0], s.others[1], s.others[2]]
    return learnt_numbers(call, s, x, wanted, found, which, k, s.p.dim(s.others[0], 1), s.p.dim(s.others[0], 2), classes)


def _learned(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var x = as_sets(s, s.arg(String("X")))
    if s.arg(String(MEMBER_FIT_ROWS)) < 0:
        return learned_shares(s, x, s.others[0], s.others[1], s.others[2])
    var k = s.p.dim(s.others[0], 0)
    var length = s.p.dim(s.others[0], 1)
    var d = s.p.dim(s.others[0], 2)
    var classes = s.p.dim(s.others[2], 0)
    var all = _learnt_row(call, s, -2)
    return learned_shares(s, x, learnt_part(s, all, 0, k, length, d, classes), learnt_part(s, all, 1, k, length, d, classes),
                          learnt_part(s, all, 2, k, length, d, classes))


def _refitted(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The distances of X to the centers of its own fit."""
    var given = call.at("init")
    if given >= 0 and not call.is_text("init"):
        return -1  # (centers to begin from are an array of the construction: the fit and then transform have rules)
    var x = s.arg(String("X"))
    if s.p.rank(x) < 2:
        return -1
    var sets = as_sets(s, x)
    var keys = List[String]()
    var values = List[SchemaValue]()
    var named: List[String] = [String("n_clusters"), String("max_iter"), String("tol"), String("n_init"), String("metric"),
                               String("max_iter_barycenter"), String("random_state"), String("init"), String("gamma"),
                               String("global_constraint"), String("sakoe_chiba_radius"), String("itakura_max_slope")]
    for k in range(len(named)):  # small-loop(the fit's settings)
        own_value(call, named[k], keys, values)
    var dims: List[Int] = [call.out_shape.d[1], s.p.dim(sets, 1), s.p.dim(sets, 2)]
    var centers = s.call_with(String("tsml.time_series_kmeans_fit"), [String("X")], [sets], keys, values, dims)
    return sets_apart(call, s, sets, centers, call.text("metric", String("euclidean")))


def _biased(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The biases of a fit on the series of the fit, by its function, which has the rule."""
    var multi = call.name.startswith("MultiRocket.")
    var keys = List[String]()
    var values = List[SchemaValue]()
    _fit_settings(call, multi, keys, values)
    var count = call.out_shape.d[0]
    var name = String("tsml.multi_rocket_fit") if multi else String("tsml.mini_rocket_fit")
    var fitted = s.call_with(name, [String("X")], [s.arg(String(MEMBER_FIT_ROWS))], keys, values, [3, count])
    return s.part(fitted, 3 if call.name.endswith(".biases_diff_") else 1, [count])


def _state(call: RuleCall, mut s: RuleStatement, word: String) raises -> Int:
    if word == "refitted":
        return _refitted(call, s)
    if word == "drawn":
        var x = s.arg(String("X"))
        return _drawn(call, s, x, x)
    if word == "biases":
        return _biased(call, s)
    if word == "rows":
        return as_sets(s, s.arg(String(MEMBER_FIT_ROWS)))
    if word == "learned":
        return _learned(call, s)
    if word == "learnt":
        return _learnt_row(call, s, 0 if call.name.endswith(".shapelets_") else (1 if call.name.endswith(".coef_") else (
            2 if call.name.endswith(".intercept_") else 4)))
    var rows = s.arg(String(MEMBER_FIT_ROWS))
    if word == "apart" or word == "settled":
        var metric = call.text("metric", String("euclidean"))
        var centers = s.others[0]
        if rows >= 0:
            var fitted = as_sets(s, rows)
            centers = settled_centers(call, s, fitted, s.others[0], s.others[1], metric)
            if call.name.endswith(".cluster_centers_"):
                return centers
            if word == "settled":
                return settled_inertia(call, s, fitted, s.others[0], s.others[1], metric)
        return sets_apart(call, s, as_sets(s, s.arg(String("X"))), centers, metric)
    var x = as_sets(s, s.arg(String("X")))
    var fitted = as_sets(s, rows) if rows >= 0 else s.others[1]
    if word == "votes":
        return votes_by_distance(call, s, x, fitted, s.others[0])
    var apart = sets_apart(call, s, x, fitted, call.text("metric", String("dtw")))
    return s.picked(apart, s.hold(s.others[0]))


# ---------------------------------------------------------------- the convolution kernels


def _fit_settings(call: RuleCall, multi: Bool, mut keys: List[String], mut values: List[SchemaValue]):
    """The settings of a MiniRocket's or a MultiRocket's fit."""
    own_value(call, String("num_kernels"), keys, values)
    own_value(call, String("max_dilations_per_kernel"), keys, values)
    own_value(call, String("random_state"), keys, values)
    if multi:
        own_value(call, String("normalise"), keys, values)


def _drawn(call: RuleCall, mut s: RuleStatement, x: Int, rows: Int) raises -> Int:
    """transform(x) of a Rocket or a MultiRocket fitted on `rows`, both by their functions. Kernels, dilations and channels are whole
    numbers that the shape of the series decides; a MultiRocket's biases move with the series."""
    var rocket = call.name.startswith("Rocket.")
    var kernels = call.whole("num_kernels", 0)
    var keys = List[String]()
    var values = List[SchemaValue]()
    var names: List[String] = [String("X"), String("parameters_")]
    var args: List[Int] = [x]
    var how = List[String]()
    var so = List[SchemaValue]()
    own_value(call, String("normalise"), how, so)
    var dims = call.out_shape.dims()
    var made: Int
    if rocket:
        var wide = min(s.p.dim(rows, 1) if s.p.rank(rows) == 3 else 1, RK_LONGEST)
        own_value(call, String("num_kernels"), keys, values)
        own_value(call, String("random_state"), keys, values)
        var fitted = s.call_with(String("tsml.rocket_fit"), [String("X")], [rows], keys, values, [4, kernels])
        s.held.append(fitted)  # (drawn: nothing of the fit moves)
        args.append(fitted)
        args.append(s.p.output(fitted, 1, [kernels, wide]))
        args.append(s.p.output(fitted, 2, [kernels]))
        args.append(s.p.output(fitted, 3, [kernels, wide, RK_LONGEST]))
        names.append(String("channels_"))
        names.append(String("biases_"))
        names.append(String("weights_"))
        made = s.call_with(String("tsml.rocket_transform"), names, args, how, so, dims)
    else:
        var features = kernels // MR_KERNELS * MR_KERNELS
        _fit_settings(call, True, keys, values)
        var fitted = s.call_with(String("tsml.multi_rocket_fit"), [String("X")], [rows], keys, values, [3, features])
        s.held.append(fitted)  # (its first answer: whole numbers, as the third; the biases, `part`s of the same call, move)
        var theirs = s.p.output(fitted, 2, [3, features])
        args.append(fitted)
        args.append(s.part(fitted, 1, [features]))
        args.append(theirs)
        args.append(s.part(fitted, 3, [features]))
        names.append(String("biases_"))
        names.append(String("parameters_diff_"))
        names.append(String("biases_diff_"))
        made = s.call_with(String("tsml.multi_rocket_transform"), names, args, how, so, dims)
    var answer = s.answer
    stated_checked_by_size(s, made, answer)
    return made


def _kept_field(mut r: RuleBuild, call: RuleCall, state: Int, name: String, dims: List[Int], whole: Bool) raises -> Int:
    """A fitted array of the state for the backward; `whole`: int32 words, which stay that."""
    var v = member_read(r.forward, call, state, name, dims)
    r.forward.answer(v)
    r.saved.append(len(r.forward.p.outs) - 1)
    return r.backward.input(r.forward.shapes[v], whole)


def _through_fit(call: RuleCall, mut r: RuleBuild, x: Int) raises -> Bool:
    """A MultiRocket's transform in X and, through the biases, in the series of its fit."""
    var own = RuleCall(call.name, call.keys, call.values, [String("X"), String(MEMBER_FIT_ROWS)], [x, len(call.in_shapes) - 1],
                       call.in_shapes, call.in_ids, call.out_shape, 0, False)
    own.door = call.door
    own.arguments = call.arguments.copy()
    for side in range(2):  # small-loop(the backward's program, then the guard's)
        var s = stated_open(own, r, side, List[Int](), List[List[Int]]())
        var given = s.arg(String("X"))
        var rows = s.arg(String(MEMBER_FIT_ROWS))
        var y = _drawn(own, s, given, rows)
        stated_close(own, r, s, y)
    return True


def _by_kernels(call: RuleCall, mut r: RuleBuild, state: Int, given: Int) raises -> Bool:
    """Rocket.transform and MultiRocket.transform with the kernels of the state, by the function's adjoint."""
    var x = call.array("X")
    if x < 0 or state < 0 or call.output != 0 or call.complex or call.in_ids[x]:
        return False
    ref shape = call.in_shapes[x]
    var kernels = call.whole("num_kernels", 0)
    if shape.ndim < 2 or shape.ndim > 3 or kernels < 1:
        return False
    var rocket = call.name.startswith("Rocket.")
    if call.named("@fit"):
        if given != RULE_FIT_X:
            return member_setting_refuse(call, r)
        if not rocket:
            return _through_fit(call, r, x)
    if r.wants(x):
        var at: List[Int] = [x]
        var kept: List[Int] = [r.keep_input(x)]
        var names: List[String] = [String("X"), String("parameters_")]
        if rocket:
            var wide = min(shape.d[1] if shape.ndim == 3 else 1, RK_LONGEST)
            names.append(String("channels_"))
            names.append(String("biases_"))
            names.append(String("weights_"))
            kept.append(_kept_field(r, call, state, names[1], [4, kernels], True))
            kept.append(_kept_field(r, call, state, names[2], [kernels, wide], True))
            kept.append(_kept_field(r, call, state, names[3], [kernels], False))
            kept.append(_kept_field(r, call, state, names[4], [kernels, wide, RK_LONGEST], False))
        else:
            var features = kernels // MR_KERNELS * MR_KERNELS
            names.append(String("biases_"))
            names.append(String("parameters_diff_"))
            names.append(String("biases_diff_"))
            kept.append(_kept_field(r, call, state, names[1], [3, features], True))
            kept.append(_kept_field(r, call, state, names[2], [features], False))
            kept.append(_kept_field(r, call, state, names[3], [3, features], True))
            kept.append(_kept_field(r, call, state, names[4], [features], False))
        for _ in range(4):  # small-loop(the fitted arrays, which no input is)
            at.append(-1)
        var settings = String(", \"normalise\": ") + ("true" if call.truth("normalise", rocket) else "false")
        pulled_by(r, String("tsml.rocket_vjp") if rocket else String("tsml.multi_rocket_vjp"), at, kept, names, 1, settings,
                  call.out_shape.dims(), False, String(""))
    if given == RULE_FIT_X:
        r.give_zero(len(call.in_shapes) - 1)  # (Rocket's kernels are drawn by the shape of the series of the fit alone)
    return True


# ---------------------------------------------------------------- the family


struct SeriesRules(MemberFamily):
    @staticmethod
    def first() -> Int:
        return MEMBER_FIRST + 35 * MEMBER_WIDTH

    @staticmethod
    def lines() -> StaticString:
        return SERIES_LINES

    @staticmethod
    def through() -> String:
        return String("those of TimeSeriesKMeans.transform, cluster_centers_ and inertia_, of KNeighborsTimeSeriesClassifier.kneighbors, ") + (
            "predict_proba and X_fit_, of LearningShapelets.predict_proba, shapelets_, coef_, intercept_ and loss_ with the labels a tensor "
            "too, and of MultiRocket.transform and the biases of MiniRocket and MultiRocket")

    @staticmethod
    def words(name: String) raises -> String:
        if name == "KNeighborsTimeSeriesClassifier.predict_proba":
            return String(". Its rule serves weights='distance', in X and in the series of the fit; equal votes do not move between two jumps")
        if name == "MiniRocket.transform" or name == "MiniRocket.fit_transform":
            return String(". A share of places above a bias does not move between two jumps: MultiRocket's means and Rocket's greatest sums "
                          + "move with X")
        if name.startswith("LearningShapelets.") and not name.endswith(".predict"):
            return String(". Through the fit its rule serves the series, with the labels a tensor of whole numbers, of a fit that has settled "
                          + "at a least point, with at most 64 learnt numbers")
        if name == "TimeSeriesKMeans.fit_transform":
            return String(". Its rule serves init='k-means++' and 'random': with centers of your own call fit and then transform")
        return String("")

    @staticmethod
    def reads_any_fit(word: String) -> Bool:
        return word != "drawn" and word != "refitted"  # (a fit_transform is a fit of its own)

    @staticmethod
    def states_whole(word: String) -> Bool:
        return word == "kernels"

    @staticmethod
    def stated_whole(call: RuleCall, mut r: RuleBuild, word: String, state: Int, given: Int) raises -> Bool:
        return _by_kernels(call, r, state, given)

    @staticmethod
    def state_reads(call: RuleCall, word: String, mut names: List[String], mut dims: List[List[Int]]) raises -> Bool:
        return _reads(call, word, names, dims)

    @staticmethod
    def state(call: RuleCall, mut s: RuleStatement, word: String) raises -> Int:
        return _state(call, s, word)


def rule_rows_series(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the time series estimators to one question of the rule door (module note)."""
    return member_rows_of[SeriesRules](operation, ask, made)
