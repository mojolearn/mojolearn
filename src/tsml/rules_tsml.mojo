# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRADIENTS OF mojolearn.tsml inside a recorded program, with the rows of the family for the rule door (autograd/rule_door.mojo).
docs/families/tsml.md derives each.

BY ONE CALL (`_by_call`): a distance that warps time, a kernel's greatest sum, a shapelet's distance and a DTW barycenter move with their
series through what the function found on its way (the alignment, the window), and the function's own adjoint, a public function beside
it (cdist_vjp, lb_keogh_vjp, rocket_vjp, shapelet_vjp, dtw_barycenter_vjp), carries a gradient through that in one launch or a few.
soft_dtw moves with every cell of its cost matrix by the expected alignment; dtw, its limit for gamma to 0, by the best one, which
stands still between two jumps.

BY ITS FORMULA (`state`): the envelope, the mean, the scalings, the resampling, the distance profile, the matrix profile at the
neighbours it found, and the functions over those.

WHAT IS REFUSED IN WORDS: counts (MiniRocket's shares, the shares of ROCKET), places, labels; the soft-DTW barycenter, whose alignment
moves with the series through its own iteration.

CARE: once per node, output and set of shapes. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RULE_EQ, RULE_GT, RuleBuild, RuleCall, rule_mark
from autograd.function_rule_state import RuleStatement, STATED_WHOLE, stated_checked_by_size, stated_reads_all
from autograd.function_rule_steps import _counting, _index, _spread
from autograd.rule_door import RuleAsk, RuleMade
from autograd.rule_family import RuleFamily, family_stated, rule_rows_of
from core.member_schema_types import SCHEMA_VALUE_INT, SCHEMA_VALUE_TEXT, SchemaValue
from core.native_json_value import json_float_text

#: the rules' numbers: 22920 to 22939, this family's alone
comptime TSML_FIRST_RULE = 22920
comptime _PAIRS = TSML_FIRST_RULE
comptime _KEOGH = TSML_FIRST_RULE + 1
comptime _ENVELOPE = TSML_FIRST_RULE + 2
comptime _MEAN = TSML_FIRST_RULE + 3
comptime _AVERAGE = TSML_FIRST_RULE + 4
comptime _SCALE = TSML_FIRST_RULE + 5
comptime _RESAMPLE = TSML_FIRST_RULE + 6
comptime _ROCKET = TSML_FIRST_RULE + 7
comptime _SHAPELET = TSML_FIRST_RULE + 8
comptime _MASS = TSML_FIRST_RULE + 9
comptime _PROFILE = TSML_FIRST_RULE + 10
comptime _LEARNED = TSML_FIRST_RULE + 11
comptime _CENTERS = TSML_FIRST_RULE + 12
comptime _NEAREST = TSML_FIRST_RULE + 13
comptime _MOTIFS = TSML_FIRST_RULE + 14
comptime _DISCORDS = TSML_FIRST_RULE + 15
comptime _KEPT = TSML_FIRST_RULE + 16
comptime TSML_LAST_RULE = _KEPT

#: the widest envelope whose formula is written out, a term a place of the window
comptime _WIDEST = 64


# ---------------------------------------------------------------- by one call


def _real_member(call: RuleCall, name: String) -> String:
    """The node's own number `name`, as a member of a call's arguments, where it named one."""
    if call.at(name) < 0:
        return String("")
    return String(", \"") + name + "\": " + json_float_text(call.real(name, 0.0))


def _whole_member(call: RuleCall, name: String) -> String:
    if call.at(name) < 0:
        return String("")
    return String(", \"") + name + "\": " + String(call.whole(name, 0))


def _text_member(call: RuleCall, name: String) -> String:
    if not call.is_text(name):
        return String("")
    return String(", \"") + name + "\": \"" + call.text(name, "") + "\""


def _band_members(call: RuleCall) -> String:
    return (_text_member(call, String("global_constraint")) + _whole_member(call, String("sakoe_chiba_radius"))
            + _real_member(call, String("itakura_max_slope")))


def _by_call(call: RuleCall, mut r: RuleBuild, adjoint: String, own: List[String], theirs: List[String], grads: Int, settings: String,
             given_dims: List[Int], single: Bool, with_answer: String) raises -> Bool:
    """The gradients of the first `grads` arrays of `own`, by the function `adjoint`, whose arrays are `theirs`, then (with_answer not
    empty) the answer under that name, then grad, in the shape given_dims. `single`: the arrays are series, (times,) or (times, d), and
    the adjoint takes sets."""
    var at = List[Int]()
    var asked = False
    for k in range(len(own)):  # small-loop(the node's arrays)
        at.append(call.array(own[k]))
        asked = asked or (k < grads and r.wants(at[k]))
    if not asked:
        return True  # (nothing it moves with asks for a gradient: refused by its name)
    var args = List[Int]()
    var kept = List[Int]()
    for k in range(len(own)):  # small-loop(the node's arrays)
        kept.append(r.keep_input(at[k]) if at[k] >= 0 else -1)
    var answer = r.keep_answer() if with_answer.byte_length() > 0 else -1
    var g = r.gradient()
    ref p = r.backward
    var members = String("")
    for k in range(len(own)):  # small-loop(the node's arrays)
        if kept[k] < 0:
            continue
        var x = kept[k]
        if single:
            x = p.reshape(x, [1, p.dim(x, 0), p.dim(x, 1) if p.rank(x) == 2 else 1])
        members += rule_mark(theirs[k], len(args)) + ", "
        args.append(x)
    if answer >= 0:
        members += rule_mark(with_answer, len(args)) + ", "
        args.append(answer)
    members += rule_mark(String("grad"), len(args)) + settings
    args.append(p.reshape(g, given_dims))
    var called = p.call(adjoint, args, members, p.dims(args[0]))
    var made = 0
    for k in range(grads):  # small-loop(the arrays it moves with)
        if kept[k] < 0:
            continue
        var grad = called if made == 0 else p.output(called, k, p.dims(args[made]))
        made += 1
        if single:
            grad = p.reshape(grad, p.dims(kept[k]))
        r.give(at[k], grad)
    return True


def _pairs(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var single = not call.name.startswith("tsml.cdist")
    if call.output != (1 if call.name == "tsml.dtw_path" or call.name == "tsml.soft_dtw_alignment" else 0):
        return False
    var own: List[String] = [String("dataset1"), String("dataset2")]
    if call.name.startswith("tsml.soft_dtw"):
        own = [String("ts1"), String("ts2")]
    elif single:
        own = [String("s1"), String("s2")]
    var theirs: List[String] = [String("dataset1"), String("dataset2")]
    var settings: String
    if "gak" in call.name:
        settings = String(", \"metric\": \"gak\"") + _real_member(call, String("sigma"))
    elif "soft_dtw" in call.name:
        settings = String(", \"metric\": \"softdtw\"") + _real_member(call, String("gamma"))
        if call.name == "tsml.cdist_soft_dtw_normalized":
            settings += ", \"normalized\": true"
    else:
        settings = String(", \"metric\": \"dtw\"") + _band_members(call)
    var dims: List[Int] = [1, 1]
    if not single:
        dims = call.out_shape.dims()
    if not _by_call(call, r, String("tsml.cdist_vjp"), own, theirs, 2, settings, dims, single, String("")):
        return False
    r.refuse_answer(False, String("a distance is not a finite number: the band leaves no alignment of the two series"))
    return True


# ---------------------------------------------------------------- by a formula


def _as_sets(mut s: RuleStatement, x: Int) raises -> Int:
    """A set of series as (series, times, d)."""
    var rank = s.p.rank(x)
    if rank == 1:
        return s.p.reshape(x, [1, s.p.dim(x, 0), 1])
    if rank == 2:
        return s.p.reshape(x, [s.p.dim(x, 0), s.p.dim(x, 1), 1])
    return x


def _envelope(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The greatest (of -x, and its opposite: the least) over the shifts of the series by up to the radius, an end repeated past it: what
    stands twice in a window changes no greatest."""
    var x = s.arg(String("ts"))
    var n = s.p.dim(x, 0)
    var d = s.p.dim(x, 1) if s.p.rank(x) == 2 else 1
    var radius = min(call.whole("radius", 1), n - 1)
    if radius > _WIDEST:
        return -1
    var flat = s.p.reshape(x, [n, d])
    if call.output == 0:
        flat = s.p.scale(flat, Float32(-1))
    var parts = List[Int]()
    for off in range(-radius, radius + 1):  # small-loop(the window's places, at most 2 _WIDEST + 1)
        var part = flat
        if off > 0:
            var end = _spread(s.p, s.p.narrow(flat, 0, n - 1, 1), [off, d])
            part = s.p.join([s.p.narrow(flat, 0, off, n - off), end], 0)
        elif off < 0:
            var end = _spread(s.p, s.p.narrow(flat, 0, 0, 1), [-off, d])
            part = s.p.join([end, s.p.narrow(flat, 0, 0, n + off)], 0)
        parts.append(s.p.reshape(part, [1, n, d]))
    var stack = s.p.join(parts, 0)
    var made = s.p.largest(stack, [0])
    if call.output == 0:
        made = s.p.scale(made, Float32(-1))
    return made


def _mean(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var x = _as_sets(s, s.arg(String("X")))
    var n = s.p.dim(x, 0)
    var w = s.arg(String("weights"))
    if w < 0:
        return s.mean(x, [0])
    var wide = s.p.reshape(w, [n, 1, 1])
    return s.p.div(s.p.sum(s.p.mul(x, wide), [0]), s.p.sum(wide, [0]))


def _scaled(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var x = _as_sets(s, s.arg(String("X")))
    var from_: Int
    var spread: Int
    var by: Float64
    var plus: Float64
    if call.name == "tsml.time_series_scaler_min_max":
        from_ = s.p.scale(s.p.largest(s.p.scale(x, Float32(-1)), [1]), Float32(-1))
        spread = s.p.sub(s.p.largest(x, [1]), from_)
        plus = 0.0
        by = 1.0
        var k = call.at("value_range")
        if k >= 0:
            if len(call.values[k].numbers) != 2:
                return -1
            plus = call.values[k].numbers[0]
            by = call.values[k].numbers[1] - plus
    else:
        from_ = s.mean(x, [1])
        var gap = s.p.sub(x, from_)
        var variance = s.mean(s.p.mul(gap, gap), [1])
        var none = s.p.compare(RULE_EQ, variance, s.p.number(variance, Float32(0)))
        spread = s.p.sqrt(s.p.pick(none, s.p.number(variance, Float32(1)), variance))
        plus = call.real("mu", 0.0)
        by = call.real("std", 1.0)
    var flat = s.p.compare(RULE_EQ, spread, s.p.number(spread, Float32(0)))
    spread = s.p.pick(flat, s.p.number(spread, Float32(1)), spread)
    var z = s.p.div(s.p.sub(x, from_), spread)
    var made = s.p.add(s.p.scale(z, Float32(by)), s.p.number(z, Float32(plus)))
    var answer = s.answer
    stated_checked_by_size(s, made, answer)
    return made


def _resampled(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The matrix of the lines, row i of it 1 - |place_i - j| where that is above 0, times the series."""
    var x = _as_sets(s, s.arg(String("X")))
    var n = s.p.dim(x, 0)
    var m = s.p.dim(x, 1)
    var d = s.p.dim(x, 2)
    var size = s.p.dim(s.answer, 1)
    var step = 0.0 if size == 1 else Float64(m - 1) / Float64(size - 1)
    var places = s.p.reshape(s.p.scale(_counting(s.p, size), Float32(step)), [size, 1])
    var columns = s.p.reshape(_counting(s.p, m), [1, m])
    var away = s.p.abs(s.p.sub(places, columns))
    var hat = s.p.sub(s.p.number(away, Float32(1)), away)
    var lines = s.hold(s.most_of(hat, s.p.number(hat, Float32(0))))
    var by_time = s.p.reshape(s.p.permute(x, [1, 0, 2]), [m, n * d])
    var made = s.p.permute(s.p.reshape(s.p.matmul(lines, by_time), [size, n, d]), [1, 0, 2])
    var answer = s.answer
    stated_checked_by_size(s, made, answer)
    return made


def _windows(mut s: RuleStatement, x: Int, starts: Int, m: Int) raises -> Int:
    """The windows of m numbers of the list x that begin at the whole numbers `starts`: (starts, m)."""
    var rows = s.p.dim(starts, 0)
    var at = s.p.add(s.p.reshape(starts, [rows, 1]), s.p.reshape(_counting(s.p, m), [1, m]))
    return _index(s.p, x, [at], [rows, m])


def _apart(mut s: RuleStatement, a: Int, b: Int, m: Int, known: Int) raises -> Int:
    """The z-normalized distances of the rows of a and b, which are known: known + (v - v) / (2 known), v = 2 m (1 - r) their squares. At a
    distance of 0 the root has a corner, and its slope is taken as 0."""
    var left = s.p.sub(a, s.mean(a, [1]))
    var right = s.p.sub(b, s.mean(b, [1]))
    var product = s.p.sum(s.p.mul(left, right), [1])
    var sizes = s.p.mul(s.p.sum(s.p.mul(left, left), [1]), s.p.sum(s.p.mul(right, right), [1]))
    var none = s.p.compare(RULE_EQ, sizes, s.p.number(sizes, Float32(0)))
    var r = s.p.div(product, s.p.sqrt(s.p.pick(none, s.p.number(sizes, Float32(1)), sizes)))
    var v = s.p.scale(r, Float32(-2.0 * Float64(m)))
    var still = s.hold(v)
    var d = s.hold(s.p.reshape(known, s.p.dims(v)))
    var some = s.p.compare(RULE_GT, d, s.p.number(d, Float32(0)))
    var safe = s.p.pick(some, d, s.p.number(d, Float32(1)))
    var slope = s.hold(s.p.div(s.p.scale(some, Float32(0.5)), safe))
    return s.p.add(d, s.p.mul(s.p.sub(v, still), slope))


def _profiled(rule: Int, call: RuleCall, mut s: RuleStatement) raises -> Int:
    if call.output != 0:
        return -1
    if rule == _MASS:
        var query = s.arg(String("Q"))
        var m = s.p.dim(query, 0)
        var windows = s.p.dim(s.answer, 0)
        var t = _windows(s, s.arg(String("T")), _counting(s.p, windows), m)
        var known = s.answer
        return _apart(s, t, s.p.reshape(query, [1, m]), m, known)
    var a = s.arg(String("T_A"))
    var b = s.arg(String("T_B"))
    var windows = s.p.dim(s.answer, 0)
    var m = s.p.dim(a, 0) - windows + 1
    var left = _windows(s, a, _counting(s.p, windows), m)
    # (a window without a neighbour is at infinity, and the guard refuses it)
    var places = s.most_of(s.others[0], s.p.number(s.others[0], Float32(0)))
    var right = _windows(s, b if b >= 0 else a, s.hold(places), m)
    var known = s.answer
    return _apart(s, left, right, m, known)


def _learned(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The softmax of the shapelets' distances times the weights: shapelet_transform moves by its own rule."""
    var x = _as_sets(s, s.arg(String("X")))
    var k = s.arg(String("shapelets_"))
    var weights = s.arg(String("coef_"))
    var bias = s.arg(String("intercept_"))
    var n = s.p.dim(x, 0)
    var apart = s.call(String("tsml.shapelet_transform"), [String("X"), String("shapelets")], [x, k], [n, s.p.dim(k, 0)])
    var scores = s.p.add(s.p.matmul(apart, weights), s.p.reshape(bias, [1, s.p.dim(bias, 0)]))
    var top = s.hold(s.p.largest(scores, [1]))
    var shares = s.exp(s.p.sub(scores, top))
    return s.p.div(shares, s.p.sum(shares, [1]))


def _at_places(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """discords: the profile's numbers at the places found."""
    var count = s.p.dim(s.answer, 0)
    var places = s.hold(s.others[0])
    return _index(s.p, s.arg(String("P")), [places], [count])


def _repeated(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """motifs: the distances of the matches from the first of their row, at the places found."""
    var t = s.arg(String("T"))
    var found = s.p.dim(s.answer, 0)
    var columns = s.p.dim(s.answer, 1)
    var m = s.p.dim(t, 0) - s.p.dim(s.arg(String("P")), 0) + 1
    # (a place -1 ends a shorter row: its distance is NaN, and the guard refuses the answer)
    var places = s.hold(s.most_of(s.others[0], s.p.number(s.others[0], Float32(0))))
    var first = _spread(s.p, s.p.narrow(places, 1, 0, 1), [found, columns])
    var left = _windows(s, t, s.p.line(first), m)
    var right = _windows(s, t, s.p.line(places), m)
    var known = s.p.line(s.answer)
    return _apart(s, left, right, m, known)


def _to_sets(call: RuleCall, mut s: RuleStatement, other: String, default: String) raises -> Int:
    """The matrix of distances between X and the fitted series `other`, of the call's metric or of `default`."""
    var x = _as_sets(s, s.arg(String("X")))
    var c = _as_sets(s, s.arg(other))
    var dims: List[Int] = [s.p.dim(x, 0), s.p.dim(c, 0)]
    var metric = call.text("metric", default)
    var keys = List[String]()
    var values = List[SchemaValue]()
    var name = String("tsml.cdist_dtw")
    if metric == "softdtw":
        name = String("tsml.cdist_soft_dtw")
        _own(call, String("gamma"), keys, values)
    elif metric == "euclidean":
        keys.append(String("global_constraint"))
        values.append(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, String("sakoe_chiba")))
        keys.append(String("sakoe_chiba_radius"))
        values.append(SchemaValue(SCHEMA_VALUE_INT, 0.0, Int64(0), String("")))
    else:
        _own(call, String("global_constraint"), keys, values)
        _own(call, String("sakoe_chiba_radius"), keys, values)
        _own(call, String("itakura_max_slope"), keys, values)
    return s.call_with(name, [String("dataset1"), String("dataset2")], [x, c], keys, values, dims)


def _own(call: RuleCall, key: String, mut keys: List[String], mut values: List[SchemaValue]):
    """The node's own value of `key`, where it named one."""
    var k = call.at(key)
    if k >= 0:
        keys.append(key.copy())
        values.append(call.values[k].copy())


# ---------------------------------------------------------------- the family


struct TsmlRules(RuleFamily):
    @staticmethod
    def find(name: String) raises -> Int:
        if not name.startswith("tsml."):
            return -1
        if (name == "tsml.dtw" or name == "tsml.dtw_path" or name == "tsml.soft_dtw" or name == "tsml.soft_dtw_alignment"
                or name == "tsml.gak" or name == "tsml.cdist_dtw" or name == "tsml.cdist_soft_dtw"
                or name == "tsml.cdist_soft_dtw_normalized" or name == "tsml.cdist_gak"):
            return _PAIRS
        if name == "tsml.lb_keogh":
            return _KEOGH
        if name == "tsml.lb_envelope":
            return _ENVELOPE
        if name == "tsml.euclidean_barycenter":
            return _MEAN
        if name == "tsml.dtw_barycenter_averaging":
            return _AVERAGE
        if name == "tsml.time_series_scaler_mean_variance" or name == "tsml.time_series_scaler_min_max":
            return _SCALE
        if name == "tsml.time_series_resampler":
            return _RESAMPLE
        if name == "tsml.rocket_transform":
            return _ROCKET
        if name == "tsml.shapelet_transform":
            return _SHAPELET
        if name == "tsml.mass":
            return _MASS
        if name == "tsml.stump":
            return _PROFILE
        if name == "tsml.learning_shapelets_predict_proba":
            return _LEARNED
        if name == "tsml.time_series_kmeans_transform":
            return _CENTERS
        if name == "tsml.kneighbors_time_series_kneighbors":
            return _NEAREST
        if name == "tsml.motifs":
            return _MOTIFS
        if name == "tsml.discords":
            return _DISCORDS
        if name == "tsml.kneighbors_time_series_fit":
            return _KEPT
        return -1

    @staticmethod
    def holds(rule: Int) -> Bool:
        return rule >= TSML_FIRST_RULE and rule <= TSML_LAST_RULE

    @staticmethod
    def words(name: String) raises -> String:
        if not name.startswith("tsml."):
            return String("")
        if name == "tsml.dtw_path" or name == "tsml.soft_dtw_alignment":
            return String(". Its rule serves the distance in both series; a path is a list of places, and the expected alignment is itself "
                          + "the gradient of soft_dtw in the costs")
        if name == "tsml.softdtw_barycenter":
            return String(". The barycenter moves with its series through its own iteration, which has no rule here: differentiate "
                          + "cdist_soft_dtw, whose sum it makes least, or dtw_barycenter_averaging")
        if name == "tsml.dtw_barycenter_averaging":
            return String(". Its rule serves X, the weights held")
        if name == "tsml.lb_envelope":
            return String(". Its rule serves a radius of at most 64")
        if name == "tsml.mini_rocket_transform" or name == "tsml.multi_rocket_transform":
            return String(". Its features are taken over the places above a bias and have no rule: rocket_transform's greatest sums move with X")
        if name == "tsml.rocket_transform":
            return String(". Its rule serves X, of a drawn set of kernels; the shares of positive sums do not move between two jumps")
        if name.endswith("_vjp"):
            return String(". It is itself a gradient, and a second derivative of one is not offered")
        return String(". The rules of mojolearn.tsml serve the distances, the envelope, the barycenters by mean and by DTW, the scalings, the "
                      + "resampling, rocket_transform, shapelet_transform, mass, stump's P and the distances of motifs, discords and "
                      + "neighbours in their series")

    @staticmethod
    def constants(call: RuleCall) raises -> List[String]:
        """What an answer does not depend on: where an iteration begins."""
        var none = List[String]()
        if call.name == "tsml.dtw_barycenter_averaging":
            none.append(String("init_barycenter"))
        elif call.name == "tsml.motifs":
            none.append(String("P"))  # (it says which windows are taken)
        return none^

    @staticmethod
    def inlines(rule: Int) -> Bool:
        return True

    @staticmethod
    def outputs(rule: Int, call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]) raises:
        if (rule == _PROFILE or rule == _NEAREST or rule == _MOTIFS or rule == _DISCORDS) and call.output == 0:  # (the places)
            outputs.append(STATED_WHOLE + 1)
            dims.append(call.out_shape.dims())

    @staticmethod
    def written(rule: Int, call: RuleCall, mut r: RuleBuild, arguments: String, extent: Int) raises -> Bool:
        if call.complex or not stated_reads_all(call, True):
            return False
        if rule == _PAIRS:
            return _pairs(call, r)
        if rule == _KEOGH:
            var names: List[String] = [String("ts_query"), String("ts_candidate")]
            if not _by_call(call, r, String("tsml.lb_keogh_vjp"), names, names, 2, _whole_member(call, String("radius")), [1], False,
                            String("")):
                return False
            # (at a bound of 0 the root has a corner: every slope is 0 there)
            r.refuse_answer(False, String("the bound is not a finite number"))
            return True
        if rule == _AVERAGE:
            var names: List[String] = [String("X"), String("weights")]
            if call.output != 0 or r.wants(call.array("weights")):
                return False
            return _by_call(call, r, String("tsml.dtw_barycenter_vjp"), names, names, 1, _band_members(call), call.out_shape.dims(), False,
                            String("barycenter"))
        if rule == _ROCKET:
            var names: List[String] = [String("X"), String("parameters_"), String("channels_"), String("biases_"), String("weights_")]
            for k in range(1, 5):  # small-loop(the fit's arrays)
                if r.wants(call.array(names[k])):
                    return False
            var normalise = String(", \"normalise\": ") + ("true" if call.truth("normalise", True) else "false")
            return _by_call(call, r, String("tsml.rocket_vjp"), names, names, 1, normalise, call.out_shape.dims(), False, String(""))
        if rule == _SHAPELET:
            var names: List[String] = [String("X"), String("shapelets")]
            if call.output != 0:
                return False
            return _by_call(call, r, String("tsml.shapelet_vjp"), names, names, 2, String(""), call.out_shape.dims(), False, String(""))
        return family_stated[TsmlRules](rule, call, r)

    @staticmethod
    def state(rule: Int, call: RuleCall, mut s: RuleStatement) raises -> Int:
        if rule == _ENVELOPE:
            return _envelope(call, s)
        if rule == _MEAN:
            return _mean(call, s)
        if rule == _SCALE:
            return _scaled(call, s)
        if rule == _RESAMPLE:
            return _resampled(call, s)
        if rule == _MASS or rule == _PROFILE:
            return _profiled(rule, call, s)
        if rule == _LEARNED:
            return _learned(call, s)
        if rule == _CENTERS:  # TimeSeriesKMeans' transform is the matrix of distances of its metric
            return _to_sets(call, s, String("cluster_centers_"), String("euclidean"))
        if call.output != 0:
            return -1
        if rule == _NEAREST:
            var apart = _to_sets(call, s, String("X_fit_"), String("dtw"))
            return s.picked(apart, s.hold(s.others[0]))
        if rule == _MOTIFS:
            return _repeated(call, s)
        if rule == _DISCORDS:
            return _at_places(call, s)
        if rule == _KEPT:  # (X itself, as a set)
            return _as_sets(s, s.arg(String("X")))
        return -1


def rule_rows_tsml(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the time series functions' rules to one question of the rule door (module note)."""
    return rule_rows_of[TsmlRules](operation, ask, made)
