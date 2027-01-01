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

THE FITS that end at a least point or a fixed point (k-means, learned shapelets) and the votes: tsml/rules_tsml_fits.mojo.

WHAT IS REFUSED IN WORDS: counts (MiniRocket's shares, the shares of ROCKET), places, labels; a fit or a barycenter that did not settle;
the DTW barycenter in its weights where a series has two best alignments with it.

CARE: once per node, output and set of shapes. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RULE_EQ, RULE_GT, RuleBuild, RuleCall
from autograd.function_rule_state import RuleStatement, STATED_WHOLE, stated_checked_by_size, stated_reads_all
from autograd.function_rule_steps import _counting, _index, _spread
from autograd.function_node_words import FN_EXTENT_DET, FN_EXTENT_NONE
from autograd.rule_door import RuleAsk, RuleMade, RULE_OP_EXTENT
from autograd.rule_family import RuleFamily, family_stated, rule_rows_of
from core.member_schema_types import SCHEMA_VALUE_INT, SchemaValue
from core.native_json_value import json_float_text
from std.math import ceil
from tsml.rule_steps_tsml import as_sets as _as_sets, learned_shares, most_in_runs, own_value as _own, pulled_by, sets_apart
from tsml.rules_tsml_fits import (
    fits_constants, fits_outputs, fits_state, learnt_extent, learnt_outputs, learnt_state,
)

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
comptime _LEARNT = TSML_FIRST_RULE + 16     # learning_shapelets_fit (its binding reads the extents of what was learnt)
comptime _MEANS = TSML_FIRST_RULE + 17      # multi_rocket_transform
comptime _BIASES = TSML_FIRST_RULE + 18     # mini_rocket_fit, multi_rocket_fit
comptime _FITTED = TSML_FIRST_RULE + 19     # time_series_kmeans_fit, kneighbors_time_series_fit, the votes (tsml/rules_tsml_fits.mojo)
comptime TSML_LAST_RULE = _FITTED

#: the most parts of snippets, all together, that the rule of their distances compares: a call of `mass` each
comptime _MOST_PARTS = 64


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
    var kept = List[Int]()
    for k in range(len(own)):  # small-loop(the node's arrays)
        kept.append(r.keep_input(at[k]) if at[k] >= 0 else -1)
    pulled_by(r, adjoint, at, kept, theirs, grads, settings, given_dims, single, with_answer)
    return True


def _pairs(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var single = not call.name.startswith("tsml.cdist")
    if call.output != (1 if call.name == "tsml.dtw_path" or call.name == "tsml.soft_dtw_alignment" else 0):
        return False
    var own: List[String] = [String("dataset1"), String("dataset2")]
    if single:
        own = [String("s1"), String("s2")]
    var theirs: List[String] = [String("dataset1"), String("dataset2")]
    var settings: String
    if "gak" in call.name:
        settings = String(", \"metric\": \"gak\"") + _real_member(call, String("sigma"))
    elif "soft_dtw" in call.name:
        settings = String(", \"metric\": \"softdtw\"") + _real_member(call, String("gamma")) + _band_members(call)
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


def _envelope(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The greatest (of -x, and its opposite: the least) of every run of 2 radius + 1 numbers of the series with each end repeated past
    it: what stands twice in a run changes no greatest. Of two equal numbers each gets a share."""
    var x = s.arg(String("ts"))
    var n = s.p.dim(x, 0)
    var d = s.p.dim(x, 1) if s.p.rank(x) == 2 else 1
    var radius = min(call.whole("radius", 1), n - 1)
    var flat = s.p.reshape(x, [n, d])
    if call.output == 0:
        flat = s.p.scale(flat, Float32(-1))
    if radius > 0:
        var before = _spread(s.p, s.p.narrow(flat, 0, 0, 1), [radius, d])
        var after = _spread(s.p, s.p.narrow(flat, 0, n - 1, 1), [radius, d])
        flat = s.p.join([before, flat, after], 0)
    var made = most_in_runs(s, flat, 2 * radius + 1, 0)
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
    var whole = s.p.dims(x)
    if not call.truth("per_feature", True):  # (a series' coordinates as one list of numbers)
        x = s.p.reshape(x, [whole[0], whole[1] * whole[2], 1])
    var over: List[Int] = [1]
    if not call.truth("per_timeseries", True):  # (one pair a coordinate, of the numbers of every series)
        over = [0, 1]
    var from_: Int
    var spread: Int
    var by: Float64
    var plus: Float64
    if call.name == "tsml.time_series_scaler_min_max":
        from_ = s.p.scale(s.p.largest(s.p.scale(x, Float32(-1)), over), Float32(-1))
        spread = s.p.sub(s.p.largest(x, over), from_)
        plus = 0.0
        by = 1.0
        var k = call.at("value_range")
        if k >= 0:
            if len(call.values[k].numbers) != 2:
                return -1
            plus = call.values[k].numbers[0]
            by = call.values[k].numbers[1] - plus
    else:
        from_ = s.mean(x, over)
        var gap = s.p.sub(x, from_)
        var variance = s.mean(s.p.mul(gap, gap), over)
        var none = s.p.compare(RULE_EQ, variance, s.p.number(variance, Float32(0)))
        spread = s.p.sqrt(s.p.pick(none, s.p.number(variance, Float32(1)), variance))
        plus = call.real("mu", 0.0)
        by = call.real("std", 1.0)
    var flat = s.p.compare(RULE_EQ, spread, s.p.number(spread, Float32(0)))
    spread = s.p.pick(flat, s.p.number(spread, Float32(1)), spread)
    var z = s.p.div(s.p.sub(x, from_), spread)
    var made = s.p.reshape(s.p.add(s.p.scale(z, Float32(by)), s.p.number(z, Float32(plus))), whole)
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


def _compared(call: RuleCall, mut s: RuleStatement, a: Int, b: Int, m: Int, known: Int) raises -> Int:
    """The distances of the rows of a and b, which are known, as the call compares windows: `_apart`, or with normalize=False the root of
    order p of the sum S of |a - b|^p, which moves by known^(1 - p) / p times S and not at all at a distance of 0."""
    if call.truth("normalize", True):
        return _apart(s, a, b, m, known)
    var p = call.real("p", 2.0)
    var gap = s.p.abs(s.p.sub(a, b))
    var sum = s.p.sum(gap if p == 1.0 else s.p.power(gap, Float32(p)), [1])
    var still = s.hold(sum)
    var d = s.hold(s.p.reshape(known, s.p.dims(sum)))
    var some = s.p.compare(RULE_GT, d, s.p.number(d, Float32(0)))
    var safe = s.p.pick(some, d, s.p.number(d, Float32(1)))
    var slope = s.hold(s.p.scale(s.p.mul(some, s.p.power(safe, Float32(1.0 - p))), Float32(1.0 / p)))
    return s.p.add(d, s.p.mul(s.p.sub(sum, still), slope))


def _piece_apart(mut s: RuleStatement, piece: Int, t: Int, size: Int, parts: Int, rank: Int, keys: List[String],
                 values: List[SchemaValue]) raises -> Int:
    """The distances of a piece of T from every window of T as long as it: `mass` of each of its `parts` parts of `size` times against T, a
    row a part, and at a window the number at place `rank`, in order, among the least of each row over the window's parts and the least
    over the rows at each of the window's parts. Which number that is stands still between two jumps."""
    var windows = s.p.dim(t, 0) - size + 1
    var rows = List[Int]()
    for r in range(parts):  # small-loop(the piece's parts: at most _MOST_PARTS)
        var part = s.p.narrow(piece, 0, r, size)
        var apart = s.call_with(String("tsml.mass"), [String("Q"), String("T")], [part, t], keys, values, [windows])
        rows.append(s.p.reshape(apart, [1, windows]))
    var cells = s.p.join(rows, 0)
    if parts == 1:
        return s.p.reshape(cells, [windows])
    var wide = windows - parts + 1
    var less = s.p.scale(cells, Float32(-1))
    var of_piece = s.p.scale(most_in_runs(s, less, parts, 1), Float32(-1))  # (parts, wide)
    var down = s.p.line(s.p.scale(s.p.largest(less, [0]), Float32(-1)))
    var at = s.p.add(s.p.reshape(_counting(s.p, wide), [wide, 1]), s.p.reshape(_counting(s.p, parts), [1, parts]))
    var of_window = _index(s.p, down, [at], [wide, parts])
    var both = s.p.join([s.p.transpose(of_piece), of_window], 1)
    var order = s.places(s.hold(both), False)
    return s.p.reshape(s.picked(both, s.hold(s.p.narrow(order, 1, rank, 1))), [wide])


def _snipped(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """snippets: the pieces are T's own numbers at their places; a piece's distances are `_piece_apart`, and an area the sum of the least of
    them so far. Which pieces are taken stands still between two jumps."""
    if call.output != 0 and call.output != 2 and call.output != 4:
        return -1
    var t = s.arg(String("T"))
    var m = call.whole("m", 0)
    var starts = s.hold(s.others[0])
    var k = s.p.dim(starts, 0)
    var pieces = _windows(s, t, starts, m)
    if call.output == 0:
        return pieces
    # (the parts' times and the place of the distance taken, as tsml/chain_calls.mojo `snippets` reads them)
    var size = call.whole("s", m) if call.at("s") >= 0 else Int(ceil(call.real("percentage", 1.0) * Float64(m)))
    var compared = m - size + 1
    if size < 3 or compared < 1 or k * compared > _MOST_PARTS:
        return -1
    var rank = call.whole("mpdist_k", 0) if call.at("mpdist_k") >= 0 else Int(ceil(call.real("mpdist_percentage", 0.05) * Float64(2 * m)))
    rank = min(rank, 2 * compared - 1)
    var wide = s.p.dim(t, 0) - m + 1
    var keys = List[String]()
    var values = List[SchemaValue]()
    _own(call, String("normalize"), keys, values)
    _own(call, String("p"), keys, values)
    var made = -1
    var least = -1
    var parts = List[Int]()
    for j in range(k):  # small-loop(the snippets)
        var piece = s.p.reshape(s.p.narrow(pieces, 0, j, 1), [m])
        var apart = _piece_apart(s, piece, t, size, compared, rank, keys, values)
        if call.output == 4:
            least = apart if j == 0 else s.least_of(least, apart)
            parts.append(s.p.sum(least, [0]))
        else:
            parts.append(s.p.reshape(apart, [1, wide]))
    made = s.p.join(parts, 0)
    var answer = s.answer
    stated_checked_by_size(s, made, answer)
    return made


def _profiled(rule: Int, call: RuleCall, mut s: RuleStatement) raises -> Int:
    if call.name == "tsml.snippets":
        return _snipped(call, s)
    if call.output != 0:
        return -1
    if rule == _MASS:
        var query = s.arg(String("Q"))
        var m = s.p.dim(query, 0)
        var windows = s.p.dim(s.answer, 0)
        var t = _windows(s, s.arg(String("T")), _counting(s.p, windows), m)
        var known = s.answer
        return _compared(call, s, t, s.p.reshape(query, [1, m]), m, known)
    var a = s.arg(String("T_A"))
    var b = s.arg(String("T_B"))
    var windows = s.p.dim(s.answer, 0)
    var m = s.p.dim(a, 0) - windows + 1
    var left = _windows(s, a, _counting(s.p, windows), m)
    # (a window without a neighbour is at infinity, and the guard refuses it)
    var places = s.most_of(s.others[0], s.p.number(s.others[0], Float32(0)))
    var right = _windows(s, b if b >= 0 else a, s.hold(places), m)
    var known = s.answer
    return _compared(call, s, left, right, m, known)


def _learned(call: RuleCall, mut s: RuleStatement) raises -> Int:
    return learned_shares(s, _as_sets(s, s.arg(String("X"))), s.arg(String("shapelets_")), s.arg(String("coef_")), s.arg(String("intercept_")))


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
    return _compared(call, s, left, right, m, known)


def _to_sets(call: RuleCall, mut s: RuleStatement, other: String, default: String) raises -> Int:
    """The matrix of distances between X and the fitted series `other`, of the call's metric or of `default`."""
    var x = _as_sets(s, s.arg(String("X")))
    var c = _as_sets(s, s.arg(other))
    return sets_apart(call, s, x, c, call.text("metric", default))


def _scaled_panel(mut s: RuleStatement, x: Int) raises -> Int:
    """Each of the lists x, (n, times), less its mean and over its deviation and 1e-8 (tsml/rocket_cells.mojo TK_RK_SCALE)."""
    var gap = s.p.sub(x, s.mean(x, [1]))
    var variance = s.mean(s.p.mul(gap, gap), [1])
    var none = s.p.compare(RULE_EQ, variance, s.p.number(variance, Float32(0)))
    var deviation = s.p.sqrt(s.p.pick(none, s.p.number(variance, Float32(1)), variance))
    # (a constant list is 0 everywhere, whatever it is divided by)
    return s.p.div(gap, s.p.add(deviation, s.p.number(deviation, Float32(1e-8))))


def _biases(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """mini_rocket_fit's biases, by their own adjoint."""
    if call.output != 1:
        return False
    var names: List[String] = [String("X")]
    var settings = (_whole_member(call, String("num_kernels")) + _whole_member(call, String("max_dilations_per_kernel"))
                    + _whole_member(call, String("random_state")))
    return _by_call(call, r, String("tsml.mini_rocket_fit_vjp"), names, names, 1, settings, call.out_shape.dims(), False, String(""))


def _two_fits(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """multi_rocket_fit: mini_rocket_fit of the series, and of their first differences by the next seed."""
    if call.output != 1 and call.output != 3:
        return -1
    var x = s.arg(String("X"))
    var n = s.p.dim(x, 0)
    var times = s.p.dim(x, s.p.rank(x) - 1)
    x = s.p.reshape(x, [n, times])
    if call.truth("normalise", False):
        x = _scaled_panel(s, x)
    var seed = call.whole("random_state", 0)
    if call.output == 3:
        x = s.p.sub(s.p.narrow(x, 1, 1, times - 1), s.p.narrow(x, 1, 0, times - 1))
        seed += 1
    var keys: List[String] = [String("num_kernels"), String("random_state")]
    var values = List[SchemaValue]()
    values.append(SchemaValue(SCHEMA_VALUE_INT, 0.0, Int64(call.whole("num_kernels", 6250)), String("")))
    values.append(SchemaValue(SCHEMA_VALUE_INT, 0.0, Int64(seed), String("")))
    _own(call, String("max_dilations_per_kernel"), keys, values)
    var dims = call.out_shape.dims()
    var called = s.call_with(String("tsml.mini_rocket_fit"), [String("X")], [x], keys, values, dims)
    var made = s.part(called, 1, dims)
    var answer = s.answer
    stated_checked_by_size(s, made, answer)
    return made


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
        if name == "tsml.dtw_barycenter_averaging" or name == "tsml.softdtw_barycenter":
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
        if name == "tsml.stump" or name == "tsml.snippets":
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
        if name == "tsml.multi_rocket_transform":
            return _MEANS
        if name == "tsml.mini_rocket_fit" or name == "tsml.multi_rocket_fit":
            return _BIASES
        if name == "tsml.learning_shapelets_fit":
            return _LEARNT
        if (name == "tsml.time_series_kmeans_fit" or name == "tsml.kneighbors_time_series_fit"
                or name == "tsml.kneighbors_time_series_predict_proba"):
            return _FITTED
        return -1

    @staticmethod
    def extent_kind(rule: Int) -> Int:
        return FN_EXTENT_DET if rule == _LEARNT else FN_EXTENT_NONE  # (the extents of what was learnt, of the call's own record)

    @staticmethod
    def holds(rule: Int) -> Bool:
        return rule >= TSML_FIRST_RULE and rule <= TSML_LAST_RULE

    @staticmethod
    def words(name: String) raises -> String:
        if not name.startswith("tsml."):
            return String("")
        if name == "tsml.dtw_path" or name == "tsml.soft_dtw_alignment":
            return String(". Its rule serves the distance, with respect to s1 and s2; a path is a list of places, and the expected alignment "
                          + "is itself the gradient of soft_dtw in the costs")
        if name.startswith("tsml.cdist_") and not name.endswith("_vjp"):
            return String(". Its rule serves the distances, with respect to dataset1 and dataset2")
        if name == "tsml.shapelet_transform":
            return String(". Its rule serves the distances, with respect to X and shapelets; the places have none")
        if name == "tsml.snippets":
            return String(". Its rule serves the snippets in T, and their distances and areas where the snippets have at most 64 parts "
                          + "together, k (m - s + 1); places, shares and stretches are counts")
        if name == "tsml.mini_rocket_transform":
            return String(". A share of places above a bias does not move between two jumps: multi_rocket_transform's means and "
                          + "rocket_transform's greatest sums move with X")
        if name == "tsml.multi_rocket_transform":
            return String(". Its rule serves X and the biases, through the means of what is above them")
        if name == "tsml.mini_rocket_fit" or name == "tsml.multi_rocket_fit":
            return String(". Its rule serves the biases in X; the kernels and the dilations are fixed by the series' length")
        if name == "tsml.time_series_kmeans_fit":
            return String(". Its rule serves cluster_centers_ and inertia_ in X, of a fit that has settled; labels and rounds are counts")
        if name == "tsml.kneighbors_time_series_predict_proba":
            return String(". Its rule serves weights='distance', in both sets; equal votes do not move between two jumps")
        if name == "tsml.learning_shapelets_fit":
            return String(". Its rule serves the shapelets, the weights, the intercept and the loss in X, of a fit that has settled at a least "
                          + "point, with at most 64 learnt numbers")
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
        elif call.name == "tsml.softdtw_barycenter":
            none.append(String("init"))
        elif call.name == "tsml.motifs":
            none.append(String("P"))  # (it says which windows are taken)
        else:
            fits_constants(call.name, none)
        return none^

    @staticmethod
    def inlines(rule: Int) -> Bool:
        return True

    @staticmethod
    def outputs(rule: Int, call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]) raises:
        if call.name == "tsml.snippets":  # (the snippets' places)
            outputs.append(STATED_WHOLE + 1)
            dims.append([call.whole("k", 1)])
        elif (rule == _PROFILE or rule == _NEAREST or rule == _MOTIFS or rule == _DISCORDS) and call.output == 0:  # (the places)
            outputs.append(STATED_WHOLE + 1)
            dims.append(call.out_shape.dims())
        elif rule == _LEARNT:
            learnt_outputs(call, outputs, dims)
        elif rule == _FITTED:
            fits_outputs(call, outputs, dims)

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
            if call.output != 0:
                return False
            if call.name == "tsml.softdtw_barycenter":
                return _by_call(call, r, String("tsml.softdtw_barycenter_vjp"), names, names, 2, _real_member(call, String("gamma"))
                                + _band_members(call), call.out_shape.dims(), False, String("barycenter"))
            # (a weight moves the barycenter off a tie of two alignments to one side or the other: refused there)
            var settings = _band_members(call)
            if r.wants(call.array("weights")):
                settings += ", \"refuse_ties\": true"
            return _by_call(call, r, String("tsml.dtw_barycenter_vjp"), names, names, 2, settings, call.out_shape.dims(), False,
                            String("barycenter"))
        if rule == _BIASES and call.name == "tsml.mini_rocket_fit":
            return _biases(call, r)
        if rule == _MEANS:
            var names: List[String] = [String("X"), String("biases_"), String("biases_diff_"), String("parameters_"), String("parameters_diff_")]
            var normalise = String(", \"normalise\": ") + ("true" if call.truth("normalise", False) else "false")
            return _by_call(call, r, String("tsml.multi_rocket_vjp"), names, names, 3, normalise, call.out_shape.dims(), False, String(""))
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
        if rule == _BIASES:
            return _two_fits(call, s)
        if rule == _LEARNT:
            return learnt_state(call, s)
        if rule == _FITTED:
            return fits_state(call, s)
        if call.output != 0:
            return -1
        if rule == _NEAREST:
            var apart = _to_sets(call, s, String("X_fit_"), String("dtw"))
            return s.picked(apart, s.hold(s.others[0]))
        if rule == _MOTIFS:
            return _repeated(call, s)
        if rule == _DISCORDS:
            return _at_places(call, s)
        return -1


def rule_rows_tsml(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the time series functions' rules to one question of the rule door (module note)."""
    if operation == RULE_OP_EXTENT:
        if ask.rule != _LEARNT:
            return False
        made.number = learnt_extent(ask)
        return True
    return rule_rows_of[TsmlRules](operation, ask, made)
