# SPDX-License-Identifier: Apache-2.0
# native-check: gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""GradientBoosting fits under split constraints through the native fit,
on both columns (lane gbdt-constraints-4, 2026-11-29).

Nine fits of 300 rows x 4 features (an integer-hash stream, the same bits
on every host), four trees of depth 3, every work-changing option explicit,
each carrying its constraints as the request's ninth option string
(`gbdt/options/split_constraints_request.mojo`, the string the public fit
builds):

    0  Depthwise RMSE, monotone_constraints {0: +1, 1: +1}
    1  Lossguide Logloss, monotone_constraints [+1, -1, 0, 0] by position
    2  Depthwise RMSE, interaction_constraints [[0, 1], [2, 3]]
    3  Depthwise RMSE, reg_alpha 4
    4  Depthwise RMSE, max_delta_step 0.02
    5  Depthwise RMSE, monotone_constraints {0: +1}, monotone_penalty 4
    6  Depthwise RMSE, reg_alpha 1e9 (every gradient sum thresholded)
    7  Depthwise RMSE, interaction_constraints [[0, 1], [2, 3]], feature 3
       in four categories under cat_features (CTR columns; lane gbdt-gaps-1)
    8  Depthwise RMSE, monotone_constraints {0: +1, 3: +1}, feature 3 in
       three categories under one_hot_features (lane gbdt-gaps-1)

The target rises with feature 0, falls with feature 1 and carries the
product of features 2 and 3; unit 1's is its sign.

`test_host_text_is_device_text`: every unit's host model text is the
device's, byte for byte (the host fits across the cores first, then one
device graph at a time), and each fitted model keeps the property its
parameter promises, read with the host model-text reader:

    0, 1  the raw score never moves against a constrained feature's sign
          when that feature is swept over a 17-point grid with the others
          held at six rows' values (exact: each tree is an ordered step
          function and float32 addition is monotone in each term); and in
          every tree each split on a constrained feature has every leaf of
          its high side at or above every leaf of its low side
    8     the same sweep of numeric feature 0, and the split rule on both
          features: a split on the one-hot column sends its category (the
          high side for +1) to leaves at or above every leaf of the rest.
          The SUM over trees has no order over the categories (each tree
          ranks the category it splits off first; XGBoost's rule is per
          split), so the one-hot property is held per tree and per split
    2, 7  every tree splits on columns of one group only (unit 7: the CTR
          columns of feature 3 are columns 3 and up, in feature 3's group)
    4     no score is further from zero than trees * rate * max_delta_step
    5     the score does not move at all along the constrained feature
    6     every score is exactly zero

`test_request_text`: the request string read back into the spec
(`split_constraints_of_text`), its refusals, and the spec moved from input
features to the learner's columns (`split_constraints_on_columns`).

`test_refusals`: the host fit refuses constraints under SymmetricTree and
on a loss the constrained learner does not carry, in the device fit's words.
"""
from std.memory import Pointer

from checks.native_tests.gbdt_public_fits import (
    GbdtInputs,
    GbdtOpts,
    _DeviceFit,
    _HostFit,
    fit,
    predict,
)
from checks.native_tests.testsuite_cases import check_cases, require
from gbdt.options.split_constraints_request import (
    SplitConstraintsRequest,
    split_constraints_text,
)
from gbdt.options.split_constraints_text import (
    split_constraints_of_text,
    split_constraints_on_columns,
)
from gbdt.methods.greedy_subsets_searcher.structure_searcher_options import (
    TAllowedRows,
)
from gbdt.models.model_text import parse_f32
from std.testing import TestSuite

comptime CONS_ROWS = 300
comptime CONS_D = 4
comptime CONS_TREES = 4
#: NOT a power of two would change nothing here: 0.5 keeps the leaf bound exact
comptime CONS_RATE = 0.5
comptime CONS_UNITS = 9
comptime CONS_GRID = 17
comptime CONS_BASE = 6
comptime CONS_STEP_LIMIT = 0.02


def _unit01(i: Int, salt: Int) -> Float32:
    """A value in [0, 1) from an integer hash of (i, salt): the same bits on
    every host."""
    var h = UInt64(i) * UInt64(0x9E3779B97F4A7C15) + UInt64(salt + 1) * UInt64(0xBF58476D1CE4E5B9)
    h = (h ^ (h >> 31)) * UInt64(0x94D049BB133111EB)
    h = h ^ (h >> 29)
    return Float32(Int(h >> 40)) / Float32(16777216.0)


def _features() -> List[Float32]:
    """The fixture's X, column-major."""
    var x = List[Float32](length=CONS_ROWS * CONS_D, fill=Float32(0.0))
    for j in range(CONS_D):  # small-loop(features)
        for i in range(CONS_ROWS):  # small-loop(rows of one light fixture)
            x[j * CONS_ROWS + i] = _unit01(i, j)
    return x^


def _inputs(logloss: Bool) -> GbdtInputs:
    var x = _features()
    var y = List[Float32](length=CONS_ROWS, fill=Float32(0.0))
    for i in range(CONS_ROWS):  # small-loop(rows of one light fixture)
        var rise = Float32(2.0) * x[i]
        var fall = Float32(2.0) * x[CONS_ROWS + i]
        var both = x[2 * CONS_ROWS + i] * x[3 * CONS_ROWS + i]
        var v = rise - fall
        v = v + both
        if logloss:
            y[i] = Float32(1.0 if v > Float32(0.25) else 0.0)
        else:
            y[i] = v
    return GbdtInputs(x^, CONS_ROWS, CONS_D, y^)


def _request(unit: Int) -> SplitConstraintsRequest:
    var r = SplitConstraintsRequest()
    if unit == 0:
        r.monotone_features.append(0)
        r.monotone_signs.append(1)
        r.monotone_features.append(1)
        r.monotone_signs.append(1)
    elif unit == 1:
        r.monotone_length = CONS_D
        r.monotone_features.append(0)
        r.monotone_signs.append(1)
        r.monotone_features.append(1)
        r.monotone_signs.append(-1)
    elif unit == 2:
        r.group_offsets.append(0)
        r.group_features.append(0)
        r.group_features.append(1)
        r.group_offsets.append(2)
        r.group_features.append(2)
        r.group_features.append(3)
        r.group_offsets.append(4)
    elif unit == 3:
        r.reg_alpha = 4.0
    elif unit == 4:
        r.max_delta_step = CONS_STEP_LIMIT
    elif unit == 5:
        r.monotone_features.append(0)
        r.monotone_signs.append(1)
        r.monotone_penalty = 4.0
    elif unit == 6:
        r.reg_alpha = 1.0e9
    elif unit == 7:
        # lane gbdt-gaps-1: feature 3 is CTR-encoded (cat_features), its
        # target-statistic columns stand for it in the groups
        r.group_offsets.append(0)
        r.group_features.append(0)
        r.group_features.append(1)
        r.group_offsets.append(2)
        r.group_features.append(2)
        r.group_features.append(3)
        r.group_offsets.append(4)
    else:
        # lane gbdt-gaps-1: a rising sign on numeric feature 0 and on the
        # one-hot column 3
        r.monotone_features.append(0)
        r.monotone_signs.append(1)
        r.monotone_features.append(3)
        r.monotone_signs.append(1)
    return r^


def _opts(unit: Int) raises -> GbdtOpts:
    """The configuration of `unit`: what the public fit resolves for a
    constrained fit (the NewtonL2 score, Newton leaves, one iteration),
    spelled out."""
    var logloss = unit == 1
    var o = GbdtOpts(String("Logloss") if logloss else String("RMSE"), CONS_TREES, 3)
    o.learning_rate = CONS_RATE
    o.l2_leaf_reg = 1.0
    o.border_count = 16
    o.random_state = 7
    o.bootstrap = "No"
    o.random_strength = 0.0
    o.boost_from_average = 0
    o.score_function = "NewtonL2"
    o.leaf_method = "Newton"
    o.leaf_iterations = 1
    if logloss:
        o.grow_policy = "Lossguide"
        o.max_leaves = 8
    else:
        o.grow_policy = "Depthwise"
    if unit == 7:
        o.cat_features = [3]
    elif unit == 8:
        o.one_hot_features = [3]
    o.constraints = split_constraints_text(_request(unit))
    return o^


def _unit_inputs(unit: Int) -> GbdtInputs:
    """The fixture of `unit`: units 7 and 8 code feature 3 into categories
    (four, a CTR column under cat_features; three, a one-hot column)."""
    var inp = _inputs(unit == 1)
    if unit == 7 or unit == 8:
        var cells = Float32(4.0) if unit == 7 else Float32(3.0)
        for i in range(CONS_ROWS):  # small-loop(rows of one light fixture)
            inp.x[3 * CONS_ROWS + i] = Float32(Int(inp.x[3 * CONS_ROWS + i] * cells))
    return inp^


def _sweep(text: String, x: List[Float32], feature: Int) raises -> List[Float32]:
    """The raw scores with `feature` swept over a grid of [0, 1] and the
    other features held at the first rows' values: `[base * CONS_GRID + k]`."""
    var n = CONS_BASE * CONS_GRID
    var g = List[Float32](length=n * CONS_D, fill=Float32(0.0))
    for b in range(CONS_BASE):  # small-loop(base rows)
        for k in range(CONS_GRID):  # small-loop(grid points)
            var row = b * CONS_GRID + k
            for j in range(CONS_D):  # small-loop(features)
                g[j * n + row] = x[j * CONS_ROWS + b]
            g[feature * n + row] = Float32(k) / Float32(CONS_GRID - 1)
    return predict(text, g, n)


def _direction(text: String, x: List[Float32], feature: Int, sign: Int, what: String) raises:
    """Raise unless the scores move in `sign`'s direction along the sweep
    of `feature` (1 never down, -1 never up, 0 not at all)."""
    var p = _sweep(text, x, feature)
    for b in range(CONS_BASE):  # small-loop(base rows)
        for k in range(1, CONS_GRID):  # small-loop(grid points)
            var here = p[b * CONS_GRID + k]
            var before = p[b * CONS_GRID + k - 1]
            var wrong = False
            if sign > 0:
                wrong = here < before
            elif sign < 0:
                wrong = here > before
            else:
                wrong = here != before
            if wrong:
                raise Error(
                    what + ": the score moves against feature " + String(feature) + " (sign "
                    + String(sign) + ") at base row " + String(b) + ", grid step " + String(k)
                )


def _one_group_per_tree(text: String, what: String) raises:
    """Raise when a tree's `node <tree> <node> <feature> ...` records split
    on features of both groups ({0, 1} and {2, 3})."""
    var tree = -1
    var group = -1
    for raw in text.split("\n"):  # driver-loop: over the model text's records (a few dozen)
        var line = String(raw)
        var words = line.split(" ")
        if len(words) < 5 or String(words[0]) != "node":
            continue
        var t = Int(String(words[1]))
        var f = Int(String(words[3]))
        var g = 0 if f < 2 else 1
        if t != tree:
            tree = t
            group = g
        elif g != group:
            raise Error(what + ": tree " + String(t) + " splits on features of both interaction groups")


def _split_sides_ordered(text: String, feature: Int, sign: Int, what: String) raises:
    """Raise unless, in every tree, each split on `feature` has every leaf
    of its high side (the right child: `bin > border`, or the category of a
    one-hot node) at or above every leaf of its low side for sign +1 (at or
    below for -1). The model text's `node <t> <i> <feature> <bin> <left>
    <right> ...` records are pre-order with leaf counts (the left child is
    node i + 1, the right node i + left) and its `leaf <t> <bin> <tok>`
    records number the leaves left to right (one output: RMSE)."""
    var node_tree = List[Int]()
    var node_feature = List[Int]()
    var node_left = List[Int]()
    var node_right = List[Int]()
    var leaf_tree = List[Int]()
    var leaf_value = List[Float32]()
    for raw in text.split("\n"):  # driver-loop: over the model text's records (a few dozen)
        var line = String(raw)
        var words = line.split(" ")
        if len(words) >= 7 and String(words[0]) == "node":
            node_tree.append(Int(String(words[1])))
            node_feature.append(Int(String(words[3])))
            node_left.append(Int(String(words[5])))
            node_right.append(Int(String(words[6])))
        elif len(words) == 4 and String(words[0]) == "leaf":
            leaf_tree.append(Int(String(words[1])))
            leaf_value.append(parse_f32(String(words[3])))
    var n0 = 0
    var l0 = 0
    var checked = 0
    while n0 < len(node_tree):  # driver-loop: over the model's trees
        var t = node_tree[n0]
        var n1 = n0
        while n1 < len(node_tree) and node_tree[n1] == t:
            n1 += 1
        while l0 < len(leaf_tree) and leaf_tree[l0] != t:
            l0 += 1
        # the leaf offset of every node: its subtree's first leaf
        var offset = List[Int](length=n1 - n0, fill=0)
        for i in range(n1 - n0):  # small-loop(nodes of one shallow tree)
            var left = node_left[n0 + i]
            if left > 1:
                offset[i + 1] = offset[i]
            if node_right[n0 + i] > 1:
                offset[i + left] = offset[i] + left
        for i in range(n1 - n0):  # small-loop(nodes of one shallow tree)
            if node_feature[n0 + i] != feature:
                continue
            var lo = l0 + offset[i]
            var mid = lo + node_left[n0 + i]
            var hi = mid + node_right[n0 + i]
            var low_max = leaf_value[lo]
            for k in range(lo, mid):  # small-loop(leaves of one subtree)
                low_max = max(low_max, leaf_value[k]) if sign > 0 else min(low_max, leaf_value[k])
            for k in range(mid, hi):  # small-loop(leaves of one subtree)
                var bad = leaf_value[k] < low_max if sign > 0 else leaf_value[k] > low_max
                if bad:
                    raise Error(
                        what + ": tree " + String(t) + " node " + String(i) + " splits on feature "
                        + String(feature) + " and its high side holds leaf " + String(leaf_value[k])
                        + " against " + String(low_max) + " on its low side (sign " + String(sign) + ")"
                    )
            checked += 1
        n0 = n1
    _ = checked


def _check_property(unit: Int, text: String) raises:
    var what = "gbdt_split_constraints_fit unit " + String(unit)
    var x = _features()
    if unit == 0:
        _direction(text, x, 0, 1, what)
        _direction(text, x, 1, 1, what)
        _split_sides_ordered(text, 0, 1, what)
        _split_sides_ordered(text, 1, 1, what)
    elif unit == 1:
        _direction(text, x, 0, 1, what)
        _direction(text, x, 1, -1, what)
        _split_sides_ordered(text, 0, 1, what)
        _split_sides_ordered(text, 1, -1, what)
    elif unit == 2 or unit == 7:
        _one_group_per_tree(text, what)
    elif unit == 8:
        var coded = _unit_inputs(8)
        _direction(text, coded.x, 0, 1, what)
        _split_sides_ordered(text, 0, 1, what)
        _split_sides_ordered(text, 3, 1, what)
    elif unit == 5:
        _direction(text, x, 0, 0, what)
    elif unit == 4 or unit == 6:
        var bound = Float32(0.0)
        if unit == 4:
            bound = Float32(Float64(CONS_TREES) * CONS_RATE * CONS_STEP_LIMIT * 1.001)
        var p = predict(text, x, CONS_ROWS)
        for i in range(CONS_ROWS):  # small-loop(rows of one light fixture)
            var a = p[i]
            if a < Float32(0.0):
                a = -a
            if not (a <= bound):
                raise Error(what + ": row " + String(i) + " scores " + String(p[i])
                            + ", outside the limit " + String(bound))


def test_host_text_is_device_text() raises:
    """Every host fit across the cores first, then one device graph at a
    time against its text, then the fitted model's property."""
    var host_texts = List[String](length=CONS_UNITS, fill=String(""))
    var texts_addr = Int(host_texts.unsafe_ptr())

    def host_fit(unit: Int) raises {imm texts_addr}:
        var p = Pointer[String, MutUntrackedOrigin](unsafe_from_address=texts_addr)
        var outcome = fit[_HostFit](_opts(unit), _unit_inputs(unit))
        p[unit] = outcome.text.copy()

    var host_error = String("")
    try:
        check_cases("gbdt_split_constraints_fit host", CONS_UNITS, host_fit)
    except error:
        host_error = String(error)
    var failed = String("")
    var count = 0
    for unit in range(CONS_UNITS):  # driver-loop: one device graph at a time
        if host_texts[unit].byte_length() == 0:
            continue  # the host fit failed and is recorded
        try:
            var outcome = fit[_DeviceFit](_opts(unit), _unit_inputs(unit))
            if outcome.text != host_texts[unit]:
                raise Error(
                    "gbdt_split_constraints_fit unit " + String(unit)
                    + ": the host model text is not the device's (host "
                    + String(host_texts[unit].byte_length()) + " bytes, device "
                    + String(outcome.text.byte_length()) + ")"
                )
            _check_property(unit, outcome.text)
        except error:
            count += 1
            failed += "\n      gbdt_split_constraints_fit device row " + String(unit) + ": " + String(error)
    _ = host_texts^
    if count > 0 or host_error.byte_length() > 0:
        raise Error(host_error + ("\n" if host_error.byte_length() > 0 and count > 0 else "")
                    + ("gbdt_split_constraints_fit device: " + String(count) + " of " + String(CONS_UNITS)
                       + " cases failed" + failed if count > 0 else ""))


def test_request_text() raises:
    var r = SplitConstraintsRequest()
    r.reg_alpha = 0.5
    r.max_delta_step = 2.0
    r.monotone_penalty = 1.5
    r.monotone_length = 4
    r.monotone_features.append(0)
    r.monotone_signs.append(1)
    r.monotone_features.append(2)
    r.monotone_signs.append(-1)
    r.group_offsets.append(0)
    r.group_features.append(0)
    r.group_features.append(1)
    r.group_offsets.append(2)
    r.group_features.append(3)
    r.group_offsets.append(3)
    require(r.active(), "a request that sets a constraint is active")
    var text = split_constraints_text(r)
    var spec = split_constraints_of_text(text, 4)
    require(spec.reg_alpha == Float32(0.5) and spec.max_delta_step == Float32(2.0)
            and spec.monotone_penalty == Float32(1.5), "the three scalars cross by their bits")
    require(len(spec.monotone) == 4 and spec.monotone[0] == Int32(1) and spec.monotone[1] == Int32(0)
            and spec.monotone[2] == Int32(-1) and spec.monotone[3] == Int32(0), "the signs by feature")
    require(spec.group_count() == 2 and spec.group_offsets[1] == 2 and spec.group_offsets[2] == 3
            and spec.group_features[2] == 3, "the two groups")
    spec.check(4)
    var idle = SplitConstraintsRequest()
    require(not idle.active(), "a request that sets nothing is not active")
    var refused = 0
    try:
        _ = split_constraints_of_text(text, 5)  # four signs by position for five features
    except e:
        refused += 1
    try:
        _ = split_constraints_of_text(String("1 0 0 0 -1 1 9 1 0"), 4)  # feature 9 of 4
    except e:
        refused += 1
    try:
        # (lane w1070: this read "2 ...", which has been the bounded search's format since audit w1056a and is
        # accepted; the refusal counted here is an unknown version's)
        _ = split_constraints_of_text(String("9 0 0 0 -1 0 0"), 4)  # an unknown format version
    except e:
        refused += 1
    try:
        _ = split_constraints_of_text(String("1 0 0 0 -1 0 0 7"), 4)  # a trailing value
    except e:
        refused += 1
    require(refused == 4, "four malformed request strings refused, got " + String(refused))
    # input features to learner columns: feature 0 is CTR-encoded (two CTR
    # columns, no column of its own), features 1 and 2 keep one column each
    var column_feature: List[Int] = [-1, -1, 1, 2]
    var ctr_column: List[Int] = [0, 1]
    var ctr_feature: List[Int] = [0, 0]
    var no_ctr = List[Int]()
    var signed = SplitConstraintsRequest()
    signed.monotone_features.append(2)
    signed.monotone_signs.append(-1)
    var moved = split_constraints_on_columns(
        split_constraints_of_text(split_constraints_text(signed), 3), column_feature, 3, ctr_column, ctr_feature
    )
    require(len(moved.monotone) == 4 and moved.monotone[3] == Int32(-1) and moved.monotone[2] == Int32(0)
            and moved.monotone[0] == Int32(0), "the sign moves to its feature's column")
    var on_ctr = SplitConstraintsRequest()
    on_ctr.monotone_features.append(0)
    on_ctr.monotone_signs.append(1)
    var column_refused = 0
    try:
        _ = split_constraints_on_columns(
            split_constraints_of_text(split_constraints_text(on_ctr), 3), column_feature, 3, ctr_column, ctr_feature
        )
    except e:
        column_refused += 1
    require(column_refused == 1, "a sign on a CTR feature is refused")
    # interaction groups name SOURCE features (lane gbdt-gaps-1): feature 0's
    # two CTR columns stand for feature 0. [[1, 2]] moves to columns [2, 3],
    # and feature 0 (two columns) gets its own group [0, 1]
    var grouped = SplitConstraintsRequest()
    grouped.group_offsets.append(0)
    grouped.group_features.append(1)
    grouped.group_features.append(2)
    grouped.group_offsets.append(2)
    var on_cols = split_constraints_on_columns(
        split_constraints_of_text(split_constraints_text(grouped), 3), column_feature, 3, ctr_column, ctr_feature
    )
    require(on_cols.group_count() == 2 and on_cols.group_offsets[1] == 2 and on_cols.group_offsets[2] == 4
            and on_cols.group_features[0] == 2 and on_cols.group_features[1] == 3
            and on_cols.group_features[2] == 0 and on_cols.group_features[3] == 1,
            "groups over CTR columns: [[1, 2]] -> [[2, 3], [0, 1]]")
    # the allowed sets: below a split on CTR column 0 (feature 0, in no
    # group) its sibling column 1 stays allowed and columns 2, 3 do not;
    # below a split on column 2 (feature 1) columns 2, 3 are allowed
    var rows = TAllowedRows(4, 4, on_cols.group_count())
    var r0 = rows.child_row(0, 0, on_cols)
    require(rows.allowed[r0 * 4 + 0] == 1 and rows.allowed[r0 * 4 + 1] == 1 and rows.allowed[r0 * 4 + 2] == 0
            and rows.allowed[r0 * 4 + 3] == 0, "below a CTR column: its feature's columns only")
    var rows_b = TAllowedRows(4, 4, on_cols.group_count())
    var r2 = rows_b.child_row(0, 2, on_cols)
    require(rows_b.allowed[r2 * 4 + 0] == 0 and rows_b.allowed[r2 * 4 + 1] == 0 and rows_b.allowed[r2 * 4 + 2] == 1
            and rows_b.allowed[r2 * 4 + 3] == 1, "below feature 1 at the root: its group's columns")
    # feature 0 grouped with feature 1: [[0, 1]] -> [[0, 1, 2], [0, 1]]
    var with_ctr = SplitConstraintsRequest()
    with_ctr.group_offsets.append(0)
    with_ctr.group_features.append(0)
    with_ctr.group_features.append(1)
    with_ctr.group_offsets.append(2)
    var on_cols2 = split_constraints_on_columns(
        split_constraints_of_text(split_constraints_text(with_ctr), 3), column_feature, 3, ctr_column, ctr_feature
    )
    require(on_cols2.group_count() == 2 and on_cols2.group_offsets[1] == 3 and on_cols2.group_features[0] == 0
            and on_cols2.group_features[1] == 1 and on_cols2.group_features[2] == 2,
            "a group holding a CTR-encoded feature holds its CTR columns")
    var rows2 = TAllowedRows(4, 4, on_cols2.group_count())
    var q1 = rows2.child_row(0, 1, on_cols2)
    require(rows2.allowed[q1 * 4 + 0] == 1 and rows2.allowed[q1 * 4 + 1] == 1 and rows2.allowed[q1 * 4 + 2] == 1
            and rows2.allowed[q1 * 4 + 3] == 0, "below CTR column 1: feature 0's group")
    # a column with no source feature (a tree-CTR slot) is refused with groups
    var slotted: List[Int] = [-1, -1, 1, 2, -1]
    var slot_refused = 0
    try:
        _ = split_constraints_on_columns(
            split_constraints_of_text(split_constraints_text(grouped), 3), slotted, 3, ctr_column, ctr_feature
        )
    except e:
        slot_refused += 1
    require(slot_refused == 1, "groups with a combination column are refused")
    var plain_columns: List[Int] = [0, 1, 2]
    var same = split_constraints_on_columns(
        split_constraints_of_text(split_constraints_text(grouped), 3), plain_columns, 3, no_ctr, no_ctr
    )
    require(same.group_count() == 1 and same.group_features[1] == 2, "one column per feature: the spec itself")


def test_sets_request_text() raises:
    # (lane w1070) format 3: a HistGradientBoosting fit with categorical_features names its category-set columns
    # behind the groups, each with its category count and its missing word
    var r = SplitConstraintsRequest()
    r.rows_rule = True
    r.sets = True
    require(r.active(), "a categorical fit's request is active with no other constraint")
    require(split_constraints_text(r) == "3 0 0 0 -1 0 0 0", "the request a constructor packs: no column yet")
    r.set_features.append(1)
    r.set_counts.append(3)
    r.set_missing.append(-1)
    r.set_features.append(2)
    r.set_counts.append(5)
    r.set_missing.append(4)
    var text = split_constraints_text(r)
    require(text == "3 0 0 0 -1 0 0 2 1 3 -1 2 5 4", "the two columns in the tail: " + text)
    var spec = split_constraints_of_text(text, 4)
    require(spec.rows_rule and spec.categorical and spec.shapes_tree(), "the bounded search, with per-leaf state")
    require(spec.has_sets() and len(spec.set_feature) == 2 and spec.set_feature[0] == 1 and spec.set_feature[1] == 2,
            "the set columns")
    require(spec.set_count[0] == 3 and spec.set_count[1] == 5 and spec.set_missing[0] == Int32(-1)
            and spec.set_missing[1] == Int32(4), "their counts and missing words")
    require(spec.set_at(2) == 1 and spec.set_at(0) == -1, "a column's place among the set columns")
    var one_hot: List[Bool] = [False, True, True, False]
    spec.check_sets(one_hot)
    var none = split_constraints_of_text(String("3 0 0 0 -1 0 0 0"), 4)
    require(none.categorical and not none.has_sets() and none.shapes_tree(), "a mask that selects no column")
    var refused = 0
    try:
        var ordered: List[Bool] = [False, True, False, False]
        spec.check_sets(ordered)  # the set column 2 is not held one bin a category
    except e:
        refused += 1
    try:
        var extra: List[Bool] = [True, True, True, False]
        spec.check_sets(extra)  # a one-hot column that is no set column
    except e:
        refused += 1
    try:
        _ = split_constraints_of_text(String("3 0 0 0 -1 0 0 1 9 3 -1"), 4)  # feature 9 of 4
    except e:
        refused += 1
    try:
        _ = split_constraints_of_text(String("3 0 0 0 -1 0 0 1 1 3 3"), 4)  # a missing code past the categories
    except e:
        refused += 1
    try:
        _ = split_constraints_of_text(String("3 0 0 0 -1 1 1 1 0 1 1 3 -1"), 4)  # the constrained column 1 is categorical
        var signed = split_constraints_of_text(String("3 0 0 0 -1 1 1 1 0 1 1 3 -1"), 4)
        var hot: List[Bool] = [False, True, False, False]
        signed.check_sets(hot)
    except e:
        refused += 1
    require(refused == 5, "five malformed categorical requests refused, got " + String(refused))


def test_refusals() raises:
    var symmetric = _opts(3)
    symmetric.grow_policy = "SymmetricTree"
    var said = String("")
    try:
        _ = fit[_HostFit](symmetric, _inputs(False))
    except error:
        said = String(error)
    require("require grow_policy Depthwise or Lossguide" in said, "SymmetricTree with reg_alpha: " + said)
    var loss = _opts(3)
    loss.loss = "Poisson"
    said = String("")
    try:
        _ = fit[_HostFit](loss, _inputs(False))
    except error:
        said = String(error)
    require("support RMSE, Logloss and CrossEntropy" in said, "Poisson with reg_alpha: " + said)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
