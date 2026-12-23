# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE STATISTICS OF y THAT THE DUMMY ESTIMATORS PREDICT, AND THEIR ANSWERS (lane w743, 2026-12-23; over a column since
audit w743a; scikit-learn 1.9.1 sklearn/dummy.py, sklearn/utils/multiclass.py `class_distribution`,
sklearn/utils/stats.py `_weighted_percentile`): each class's share of the weight, a column's mean, its median and its
percentiles, a repeated row, and the draws of 'stratified' and 'uniform'. Each is the sequence of its launches, once for
the host column and the device column (x_prep/dummy_cells.mojo `DmColumn`); what a launch writes is `dm_cell`'s.

EVERY PASS OVER ROWS RUNS ON THE COLUMN ASKED FOR. The host works on a handful of words: one an output or a class.
Accumulators are float64: a float32 value times a float32 weight is exact in it, and the sums run over fixed leaves of
rows added in order, so they depend on y alone."""
from std.math import ceil
from std.memory import bitcast
from checks.numerics import identical_mul64
from x_prep.dummy_cells import (
    DM_CELL_CLASS_KEY, DM_CELL_CLASS_LEAF, DM_CELL_CLASS_TOTAL, DM_CELL_DRAW, DM_CELL_MARK_NARROW, DM_CELL_MARK_WIDE,
    DM_CELL_MEAN_LEAF, DM_CELL_MEAN_TOTAL, DM_CELL_PICK, DM_CELL_RANK_KEY, DM_CELL_REPEAT_NARROW, DM_CELL_REPEAT_WIDE,
    DM_CELL_START, DM_CELL_WEIGHT_FIND, DM_CELL_WEIGHT_LEAF, DM_LEAF, DM_RAN_DEVICE, DM_RAN_HOST, DmColumn, dm_args,
    dm_of_rank_word,
)

#: a sort's places are int32 on the device
comptime _MOST_ROWS = 2147483647
#: a cell's operations, for the host's task sizes: one drawn word
comptime _DRAW = 32


def dummy_served[DEVICE: Bool](estimator: String, what: String, ran: Int) raises:
    """A pass that ran elsewhere than on the column asked for is refused (AGENTS.md part 2 "a GPU request is never
    silently served on the CPU"). One compare a pass."""
    if ran != (DM_RAN_DEVICE if DEVICE else DM_RAN_HOST):
        raise Error("RuntimeError: " + estimator + "." + what + " was asked to run on the "
                    + ("GPU and ran on the CPU" if DEVICE else "CPU and ran on the GPU") + ": refused")


def _leaves(rows: Int) -> Int:
    return (rows + DM_LEAF - 1) // DM_LEAF


def _sortable(rows: Int) raises:
    if rows > _MOST_ROWS:
        raise Error("ValueError: a Dummy member's fit takes at most " + String(_MOST_ROWS) + " rows")


def dummy_class_weights[C: DmColumn](codes: Int, rows: Int, counts: List[Int64], weights: Int,
                                     mut ran: Int) raises -> List[Float64]:
    """The weight of each class, output after output: the row count of a class, or the sum of its rows' weights in row
    order. `codes` the int32 class codes, rows x outputs; `counts` each output's classes, at least 1; `weights` float32,
    one a row (0: none). A code outside an output's classes is refused. The rows are sorted by class, so a class is one
    run of rows. The codes go to the column once, whatever the outputs. `ran`: where."""
    _sortable(rows)
    var outputs = len(counts)
    var most = 1
    var columns = 0
    for j in range(outputs):  # small-loop(the outputs)
        most = max(most, Int(counts[j]))
        columns += Int(counts[j])
    # each output's run starts (its classes and one more) and class totals have their own places, so what does not size
    # a later launch comes back in one read after the outputs (audit w761: one or two reads an output)
    var order_at = rows
    var starts_at = 2 * rows
    var offsets_at = starts_at + columns + outputs
    var totals_at = offsets_at + most + 1
    var leaves_at = totals_at + columns
    var c = C(codes, rows * outputs, weights, rows if weights != 0 else 0, 0, 0, 0, 0,
              leaves_at + (_leaves(rows) + most if weights != 0 else 0))
    var held = List[Float64](capacity=columns)
    var before = 0  # the classes of the outputs before
    for j in range(outputs):  # driver-loop: over the outputs, one sort each
        var classes = Int(counts[j])
        var first = starts_at + before + j
        c.run[DM_CELL_CLASS_KEY](rows, 1, 1, dm_args(outputs, j, classes))
        c.order(rows, order_at)
        c.run[DM_CELL_START](classes + 1, 1, _DRAW, dm_args(rows, order_at, first))
        if weights != 0:
            var starts = c.take(first, classes + 1)  # the runs' lengths size the leaves
            _codes_held(starts, 0, classes, rows)
            var offsets = List[UInt64](capacity=classes + 1)
            var leaves = 0
            for k in range(classes):  # small-loop(one output's classes)
                offsets.append(UInt64(leaves))
                leaves += _leaves(Int(starts[k + 1] - starts[k]))
            offsets.append(UInt64(leaves))
            c.put(offsets_at, offsets^)
            c.run[DM_CELL_CLASS_LEAF](leaves, 1, 2 * DM_LEAF, dm_args(order_at, first, offsets_at, classes, leaves_at))
            c.run[DM_CELL_CLASS_TOTAL](classes, 1, leaves // classes + 1,
                                       dm_args(offsets_at, leaves_at, totals_at + before))
        before += classes
    if weights != 0:
        var totals = c.take(totals_at, columns)
        for k in range(columns):  # small-loop(every output's classes)
            held.append(bitcast[DType.float64](totals[k]))
    else:
        var starts = c.take(starts_at, columns + outputs)
        var at = 0
        for j in range(outputs):  # small-loop(the outputs)
            var classes = Int(counts[j])
            _codes_held(starts, at, classes, rows)
            for k in range(at, at + classes):  # small-loop(one output's classes)
                held.append(Float64(starts[k + 1] - starts[k]))
            at += classes + 1
    ran = c.finish()
    return held^


def _codes_held(starts: List[UInt64], at: Int, classes: Int, rows: Int) raises:
    """Every row of one output has a class: the run starts from `at` end at `rows`."""
    if Int(starts[at + classes]) != rows:
        raise Error("ValueError: y holds a class code outside 0 .. " + String(classes - 1))


def dummy_column_means[C: DmColumn](y: Int, rows: Int, outputs: Int, weights: Int, mut ran: Int) raises -> List[Float64]:
    """numpy.average(y, axis=0, weights): the mean of each column of the float32 y, rows x outputs. The refusal of
    weights that sum to zero is numpy's."""
    var width = outputs + 1  # (the last accumulator: the weight)
    var leaves = _leaves(rows)
    var c = C(y, rows * outputs, weights, rows if weights != 0 else 0, 0, 0, 0, 0, (leaves + 1) * width)
    c.run[DM_CELL_MEAN_LEAF](leaves, width, 2 * DM_LEAF, dm_args(rows, outputs, 1 if weights != 0 else 0))
    c.run[DM_CELL_MEAN_TOTAL](width, 1, leaves, dm_args(leaves, width, leaves * width))
    var words = c.take(leaves * width, width)
    ran = c.finish()
    var total = bitcast[DType.float64](words[outputs])
    if total == 0.0:
        raise Error("ZeroDivisionError: Weights sum to zero, can't be normalized")
    var means = List[Float64](capacity=outputs)
    for j in range(outputs):  # small-loop(the outputs)
        means.append(bitcast[DType.float64](words[j]) / total)
    return means^


def dummy_column_quantiles[C: DmColumn](y: Int, rows: Int, outputs: Int, weights: Int, fraction: Float64,
                                        mut ran: Int) raises -> List[Float64]:
    """The `fraction` quantile of each column of the float32 y, rows x outputs. Without weights numpy.percentile's
    'linear': the position (n - 1) fraction, and the straight line between its two neighbours, drawn from the nearer one
    (numpy.median is fraction 0.5: the mean of the two middle values of an even count). With weights scikit-learn's
    `_weighted_percentile` (`dm_weight_find`)."""
    _sortable(rows)
    var leaves = _leaves(rows)
    var order_at = rows
    var answer_at = 2 * rows
    var leaves_at = answer_at + 2 * outputs  # two words an output, read together after the last (audit w761)
    var c = C(y, rows * outputs, weights, rows if weights != 0 else 0, 0, 0, 0, 0,
              leaves_at + (leaves if weights != 0 else 0))
    var at = identical_mul64(Float64(rows - 1), fraction)
    var low = min(max(Int(at), 0), rows - 1)
    var gamma = at - Float64(low)
    var found = List[Float64](capacity=outputs)
    for j in range(outputs):  # driver-loop: over the outputs, one sort each
        c.run[DM_CELL_RANK_KEY](rows, 1, 1, dm_args(outputs, j))
        c.order(rows, order_at)
        if weights != 0:
            c.run[DM_CELL_WEIGHT_LEAF](leaves, 1, 2 * DM_LEAF, dm_args(rows, order_at, leaves_at))
            c.run[DM_CELL_WEIGHT_FIND](1, 1, 1, dm_args(rows, order_at, leaves_at, leaves, answer_at + 2 * j,
                                                        s0=bitcast[DType.uint64](fraction)))
        else:
            c.run[DM_CELL_PICK](2, 1, 1, dm_args(order_at, answer_at + 2 * j, low, rows - 1))
    var words = c.take(answer_at, 2 * outputs)
    for j in range(outputs):  # small-loop(the outputs)
        var a = Float64(dm_of_rank_word(words[2 * j]))
        if weights != 0:
            found.append(a)
            continue
        var b = Float64(dm_of_rank_word(words[2 * j + 1]))
        if gamma >= 0.5:
            found.append(b - identical_mul64(b - a, 1.0 - gamma))
        else:
            found.append(a + identical_mul64(b - a, gamma))
    ran = c.finish()
    return found^


# ---------------------------------------------------------------- the answers


def dummy_word[T: DType](value: Float64) -> UInt64:
    """The word of `value` in an answer of dtype T (its bits, in the low half for a 32-bit one)."""
    comptime if T == DType.float64:
        return bitcast[DType.uint64](value)
    elif T == DType.float32:
        return bitcast[DType.uint32](Float32(value)).cast[DType.uint64]()
    else:
        return UInt64(Int(value))


def dummy_repeat[C: DmColumn, T: DType](row: List[Float64], dst: Int, rows: Int) raises -> Int:
    """`row` written into each of the `rows` rows at `dst`, cast to T (int32, float32 or float64). Where it ran."""
    var width = len(row)
    comptime wide = T == DType.float64
    var cells = rows * width
    var c = C(0, 0, 0, 0, dst, 0 if wide else cells, dst, cells if wide else 0, width)
    var words = List[UInt64](capacity=width)
    for k in range(width):  # small-loop(one row)
        words.append(dummy_word[T](row[k]))
    c.put(0, words^)
    comptime if wide:
        c.run[DM_CELL_REPEAT_WIDE](rows, width, 1, dm_args(width))
    else:
        c.run[DM_CELL_REPEAT_NARROW](rows, width, 1, dm_args(width))
    return c.finish()


def dummy_limits(shares: List[Float64], first: Int, classes: Int) -> List[UInt64]:
    """One output's cumulative shares on the grid of the draws (multiples of 2^-24, exact in float32), as float32 words:
    a uniform draw is below limit c exactly when it is below the cumulative share, so the first limit past it is the
    drawn class. The last class of a positive share and those after it hold 1, whatever rounding left of the sum."""
    var last = 0
    for c in range(classes):  # small-loop(one output's classes)
        if shares[first + c] > 0.0:
            last = c
    var limits = List[UInt64](capacity=classes)
    var cumulative = 0.0
    for c in range(classes):  # small-loop(one output's classes)
        if shares[first + c] > 0.0:
            cumulative += shares[first + c]
        var limit: Float64 = 1.0 if c >= last else min(ceil(cumulative * 16777216.0) / 16777216.0, 1.0)
        limits.append(bitcast[DType.uint32](Float32(limit)).cast[DType.uint64]())
    return limits^


def _drawn[C: DmColumn](mut c: C, shares: List[Float64], counts: List[Int64], rows: Int, uniform: Bool, seed: UInt64,
                        stream: UInt64, codes_at: Int) raises:
    """Every output's drawn class of every row, into the answer o (`codes_at` -1) or the work words from there. The
    tables: the limits at 0, then each output's (first class column, classes)."""
    var total = len(shares)
    var outputs = len(counts)
    var limits = List[UInt64](capacity=total)
    var meta = List[UInt64](capacity=2 * outputs)
    var first = 0
    for j in range(outputs):  # small-loop(the outputs)
        var classes = Int(counts[j])
        limits.extend(dummy_limits(shares, first, classes))
        meta.append(UInt64(first))
        meta.append(UInt64(classes))
        first += classes
    c.put(0, limits^)
    c.put(total, meta^)
    c.run[DM_CELL_DRAW](rows, outputs, _DRAW, dm_args(outputs, total, 1 if uniform else 0, codes_at, s0=seed, s1=stream))


def dummy_draw_codes[C: DmColumn](shares: List[Float64], counts: List[Int64], dst: Int, rows: Int, uniform: Bool,
                                  seed: UInt64, stream: UInt64) raises -> Int:
    """The drawn class code of every output of every row, int32, rows x outputs at `dst`. Where it ran."""
    var outputs = len(counts)
    var c = C(0, 0, 0, 0, dst, rows * outputs, 0, 0, len(shares) + 2 * outputs)
    _drawn(c, shares, counts, rows, uniform, seed, stream, -1)
    return c.finish()


def dummy_draw_marks[C: DmColumn, T: DType](shares: List[Float64], counts: List[Int64], dst: Int, rows: Int,
                                            seed: UInt64, stream: UInt64, on: Float64, off: Float64) raises -> Int:
    """predict_proba of 'stratified': `on` at each output's drawn class and `off` at its others, cast to T, rows x every
    output's classes at `dst`; the draws are `dummy_draw_codes`'. Where it ran."""
    comptime wide = T == DType.float64
    var outputs = len(counts)
    var total = len(shares)
    var cells = rows * total
    var columns_at = total + 2 * outputs
    var codes_at = columns_at + total
    var c = C(0, 0, 0, 0, dst, 0 if wide else cells, dst, cells if wide else 0, codes_at + rows * outputs)
    _drawn(c, shares, counts, rows, False, seed, stream, codes_at)
    var columns = List[UInt64](capacity=total)
    for j in range(outputs):  # small-loop(the outputs)
        for _ in range(Int(counts[j])):  # small-loop(one output's classes)
            columns.append(UInt64(j))
    c.put(columns_at, columns^)
    var a = dm_args(total, outputs, total, columns_at, codes_at, s0=dummy_word[T](on), s1=dummy_word[T](off))
    comptime if wide:
        c.run[DM_CELL_MARK_WIDE](rows, total, 2, a)
    else:
        c.run[DM_CELL_MARK_NARROW](rows, total, 2, a)
    return c.finish()
