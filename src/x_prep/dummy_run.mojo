# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE STATISTICS OF y THAT THE DUMMY ESTIMATORS PREDICT (lane w743, 2026-12-23; scikit-learn 1.9.1 sklearn/dummy.py,
sklearn/utils/multiclass.py `class_distribution`, sklearn/utils/stats.py `_weighted_percentile`): each class's share
of the weight, a column's mean, its median and its percentiles, and the one draw of a class from its shares.

HOST FUNCTIONS ON EVERY COLUMN: y is the host array of the call, X is never read, and one pass over y ends the fit. One
body, so one set of bits. The accumulators are float64: a float32 value times a float32 weight is exact in it, and the
sums run over FIXED chunks of rows merged in chunk order, so they depend on y alone and never on the worker count.

A `List` whose address a task reads is named again after the tasks."""
from std.builtin.sort import sort
from std.memory import bitcast
from checks.numerics import ftz, identical_mul64
from core.host_parallel import host_parallelize, host_parallelize_items

comptime DmF = MutPointer[Float32, MutUntrackedOrigin]
comptime DmI = MutPointer[Int32, MutUntrackedOrigin]
comptime DmD = MutPointer[Float64, MutUntrackedOrigin]

#: The rows of one summing task: a fixed cut, part of the result's order (never the worker count)
comptime DM_CHUNK = 65536


def _chunks(rows: Int, width: Int) -> Int:
    """The fixed chunks of a sum of `width` accumulators over `rows` rows: one a DM_CHUNK of rows, or one in all when
    the accumulators are more than a chunk's rows (as many classes as rows: a chunk's own table would be larger than
    the rows it sums). A function of the sizes only."""
    return 1 if width > DM_CHUNK else max((rows + DM_CHUNK - 1) // DM_CHUNK, 1)


def _merged(sums: List[Float64], chunks: Int, width: Int) -> List[Float64]:
    """The chunks' accumulators added in chunk order. Serial: chunks x width words, at most the rows."""
    var out = List[Float64](length=width, fill=0.0)
    for c in range(chunks):  # small-loop(the chunks)
        for k in range(width):  # small-loop(the accumulators)
            out[k] += sums[c * width + k]
    return out^


def dummy_class_weights(codes: Int, rows: Int, outputs: Int, column: Int, classes: Int,
                        weights: Int) raises -> List[Float64]:
    """The weight of each class of output `column`: the row count of a class, or the sum of its rows' weights. `codes`
    the int32 class codes, rows x outputs; `weights` float32, one a row (0: none). A code outside 0 .. classes - 1 is
    refused. One task a chunk."""
    var chunks = _chunks(rows, classes)
    var size = rows if chunks == 1 else DM_CHUNK
    var sums = List[Float64](length=chunks * classes, fill=0.0)
    var bad = List[Int32](length=chunks, fill=Int32(0))
    var sp = DmD(unsafe_from_address=Int(sums.unsafe_ptr()))
    var bp = DmI(unsafe_from_address=Int(bad.unsafe_ptr()))
    var cp = DmI(unsafe_from_address=codes)

    def tally(t: Int) {imm sp, imm bp, imm cp, imm rows, imm outputs, imm column, imm classes, imm weights, imm size}:
        var to = sp + t * classes
        for i in range(t * size, min((t + 1) * size, rows)):  # native data loop (this chunk's rows)
            var code = Int(cp[i * outputs + column])
            if code < 0 or code >= classes:
                bp[t] = 1
                return
            to[code] += 1.0 if weights == 0 else Float64(ftz(DmF(unsafe_from_address=weights)[i]))

    host_parallelize(tally, chunks, rows)
    for t in range(chunks):  # small-loop(the chunks)
        if bad[t] != 0:
            raise Error("ValueError: y holds a class code outside 0 .. " + String(classes - 1))
    return _merged(sums, chunks, classes)


def dummy_column_means(y: Int, rows: Int, outputs: Int, weights: Int) raises -> List[Float64]:
    """numpy.average(y, axis=0, weights): the mean of each column of the float32 y, rows x outputs. The refusal of
    weights that sum to zero is numpy's. One task a chunk."""
    var width = outputs + 1  # (the last accumulator: the weight)
    var chunks = _chunks(rows, width)
    var size = rows if chunks == 1 else DM_CHUNK
    var sums = List[Float64](length=chunks * width, fill=0.0)
    var sp = DmD(unsafe_from_address=Int(sums.unsafe_ptr()))
    var yp = DmF(unsafe_from_address=y)

    def add_rows(t: Int) {imm sp, imm yp, imm rows, imm outputs, imm width, imm weights, imm size}:
        var to = sp + t * width
        for i in range(t * size, min((t + 1) * size, rows)):  # native data loop (this chunk's rows)
            var w = 1.0 if weights == 0 else Float64(ftz(DmF(unsafe_from_address=weights)[i]))
            for j in range(outputs):  # native data loop (one row's outputs)
                to[j] += identical_mul64(w, Float64(ftz(yp[i * outputs + j])))
            to[outputs] += w

    host_parallelize(add_rows, chunks, rows * outputs)
    var out = _merged(sums, chunks, width)
    var total = out.pop()
    if total == 0.0:
        raise Error("ZeroDivisionError: Weights sum to zero, can't be normalized")
    for j in range(outputs):  # small-loop(the outputs)
        out[j] /= total
    return out^


@always_inline
def _rank_word(value: Float32) -> UInt64:
    """The 32-bit word that orders as the finite float32 does (both zeros one word)."""
    var x = ftz(value)
    if x == Float32(0.0):
        return 0x80000000
    var bits = bitcast[DType.uint32](x)
    return UInt64(~bits) if (bits >> 31) != 0 else UInt64(bits | 0x80000000)


@always_inline
def _of_rank_word(word: UInt64) -> Float64:
    """The value `_rank_word` ordered."""
    var bits = UInt32(word & 0xFFFFFFFF)
    return Float64(bitcast[DType.float32](bits ^ 0x80000000 if (bits >> 31) != 0 else ~bits))


def _percentile_of(sorted: List[UInt64], weights: Int, fraction: Float64) -> Float64:
    """The `fraction` quantile of the ascending (value, row) words. Without weights numpy.percentile's 'linear': the
    position (n - 1) fraction, and the straight line between its two neighbours, drawn from the nearer one. With
    weights scikit-learn's `_weighted_percentile`: the first value whose cumulative weight reaches fraction x total
    (the first of positive weight for 0), the search numpy.searchsorted's."""
    var n = len(sorted)
    if weights == 0:
        var at = identical_mul64(Float64(n - 1), fraction)
        var low = min(max(Int(at), 0), n - 1)
        var gamma = at - Float64(low)
        var a = _of_rank_word(sorted[low] >> 32)
        var b = _of_rank_word(sorted[min(low + 1, n - 1)] >> 32)
        if gamma >= 0.5:
            return b - identical_mul64(b - a, 1.0 - gamma)
        return a + identical_mul64(b - a, gamma)
    var wp = DmF(unsafe_from_address=weights)
    var cumulative = List[Float64](capacity=n)
    var total = 0.0
    for i in range(n):  # native data loop (a running sum: each step reads the one before it)
        total += Float64(ftz(wp[Int(sorted[i] & 0xFFFFFFFF)]))
        cumulative.append(total)
    var target = identical_mul64(fraction, total)
    var low = 0
    var high = n
    while low < high:  # small-loop(log2 n steps)
        var mid = (low + high) // 2
        var held = cumulative[mid]
        if held < target or (target == 0.0 and held <= 0.0):
            low = mid + 1
        else:
            high = mid
    return _of_rank_word(sorted[min(low, n - 1)] >> 32)


def dummy_column_quantiles(y: Int, rows: Int, outputs: Int, weights: Int, fraction: Float64) raises -> List[Float64]:
    """The `fraction` quantile of each column of the float32 y, rows x outputs (`_percentile_of`). numpy.median without
    weights is fraction 0.5: the mean of the two middle values of an even count. One task a column; a column's sort is
    serial by nature (std sort)."""
    if rows > 4294967295:
        raise Error("ValueError: the median and quantile strategies take at most 4294967295 rows")
    var out = List[Float64](length=outputs, fill=0.0)
    var op = DmD(unsafe_from_address=Int(out.unsafe_ptr()))
    var yp = DmF(unsafe_from_address=y)

    def one(j: Int) {imm op, imm yp, imm rows, imm outputs, imm weights, imm fraction}:
        var words = List[UInt64](capacity=rows)
        for i in range(rows):  # native data loop (one column)
            words.append((_rank_word(yp[i * outputs + j]) << 32) | UInt64(i))
        sort(words)
        op[j] = _percentile_of(words, weights, fraction)

    host_parallelize_items(one, outputs, rows * outputs)
    return out^


@always_inline
def dummy_drawn_class(shares: DmD, classes: Int, unit: Float32) -> Int:
    """The class of one uniform draw in [0, 1): the first whose cumulative share passes it; the last class of a
    positive share when rounding leaves the sum at or below the draw."""
    var u = Float64(unit)
    var cumulative = 0.0
    var last = 0
    for c in range(classes):  # small-loop(one output's classes)
        if shares[c] > 0.0:
            cumulative += shares[c]
            last = c
            if u < cumulative:
                return c
    return last
