# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""CENSORED DATA AS ROWS (lane w805, 2026-12-23): scipy.stats.CensoredData(uncensored, left=, right=, interval=) and its three
class methods, laid out as one float64 array of rows (low, high): x and x for a value that is known, minus infinity and x for
one known to lie below x, x and infinity for one above, the two ends for one between. A distribution's fit reads them
(x_prep/stats_censored.mojo). Called by core/dist_law_entry.mojo for the operations LO_CENSORED and after it; SciPy 1.18.1's
checks and words (scipy/stats/_censored_data.py).

This is the arrangement of the caller's arrays in their own memory, on the host for either column: a check and a copy a value,
in chunks across the cores, no arithmetic. No state."""
from std.math import inf
from core.fn_entry_kit import fn_lent
from core.host_parallel import host_parallelize

comptime _CHUNK = 4096
comptime Rows = Span[Float64, MutUntrackedOrigin]

#: what `_breaks` looks for
comptime _NAN = 0
comptime _INFINITE = 1
#: a row's: a NaN, both ends infinite, the first above the second
comptime _ROW_NAN = 2
comptime _ROW_INFINITE = 3
comptime _ROW_TURNED = 4
comptime _ROW_CENSORED = 5


@always_inline
def _breaks[RULE: Int](values: Rows, i: Int) -> Bool:
    comptime if RULE == _NAN:
        return values[i] != values[i]
    elif RULE == _INFINITE:
        return values[i] - values[i] != 0.0
    else:
        var low = values[2 * i]
        var high = values[2 * i + 1]
        comptime if RULE == _ROW_NAN:
            return low != low or high != high
        elif RULE == _ROW_INFINITE:
            return low - low != 0.0 and high - high != 0.0
        elif RULE == _ROW_TURNED:
            return low > high
        else:
            return low != high


def rows_breaking[RULE: Int](address: Int, count: Int) -> Int:
    """How many values (or rows) break RULE (fixed chunks across the host's cores)."""
    if count <= 0:
        return 0
    var chunks = (count + _CHUNK - 1) // _CHUNK
    var found = List[Int](length=chunks, fill=0)
    var counts = Span(found)
    var values = fn_lent[DType.float64](address, count * (1 if RULE <= _INFINITE else 2))

    def one(c: Int) {imm values, imm count, imm counts}:
        var n = 0
        for i in range(c * _CHUNK, min((c + 1) * _CHUNK, count)):  # one chunk's values
            if _breaks[RULE](values, i):
                n += 1
        counts[c] = n

    host_parallelize(one, chunks, count)
    var total = 0
    for c in range(chunks):  # small-loop(the chunks' counts)
        total += found[c]
    return total


#: how a value becomes a row
comptime ROW_KNOWN = 0
comptime ROW_BELOW = 1  # known to lie below it
comptime ROW_ABOVE = 2
comptime ROW_FLAG_ABOVE = 3  # above it where its flag is set, else known
comptime ROW_FLAG_BELOW = 4
comptime ROW_ENDS = 5  # the value and the flag array's are the two ends
comptime ROW_ITSELF = 6  # rows already


def rows_put[KIND: Int](source: Int, beside: Int, count: Int, dst: Int, first: Int):
    """`count` rows of KIND from `source` (and `beside`) written to the rows at `dst` from `first` on."""
    if count <= 0:
        return
    var values = fn_lent[DType.float64](source, count * (2 if KIND == ROW_ITSELF else 1))
    var flags = fn_lent[DType.float64](beside, count)
    var rows = fn_lent[DType.float64](dst, 2 * (first + count))
    var most = inf[DType.float64]()

    def one(c: Int) {imm values, imm flags, imm rows, imm count, imm first, imm most}:
        for i in range(c * _CHUNK, min((c + 1) * _CHUNK, count)):  # one chunk's values
            var low: Float64
            var high: Float64
            comptime if KIND == ROW_ITSELF:
                low = values[2 * i]
                high = values[2 * i + 1]
            elif KIND == ROW_ENDS:
                low = values[i]
                high = flags[i]
            else:
                low = values[i]
                high = values[i]
                comptime if KIND == ROW_BELOW:
                    low = -most
                elif KIND == ROW_ABOVE:
                    high = most
                elif KIND == ROW_FLAG_ABOVE:
                    if flags[i] != 0.0:
                        high = most
                elif KIND == ROW_FLAG_BELOW:
                    if flags[i] != 0.0:
                        low = -most
            rows[2 * (first + i)] = low
            rows[2 * (first + i) + 1] = high

    host_parallelize(one, (count + _CHUNK - 1) // _CHUNK, count)


def one_dimension(name: String, address: Int, shape: List[Int], infinite: Bool) raises -> Int:
    """SciPy's `_validate_1d`: the length of a one-dimensional array without NaN (and, unless `infinite`, without infinity)."""
    if address == 0:
        return 0
    if len(shape) != 1:
        raise Error("ValueError: `" + name + "` must be a one-dimensional sequence.")
    if rows_breaking[_NAN](address, shape[0]) > 0:
        raise Error("ValueError: `" + name + "` must not contain nan.")
    if not infinite and rows_breaking[_INFINITE](address, shape[0]) > 0:
        raise Error("ValueError: `" + name + "` must contain only finite values.")
    return shape[0]


def _shape_text(shape: List[Int]) -> String:
    var text = String("(")
    for k in range(len(shape)):  # small-loop(an array's axes, a refusal's words)
        text += (", " if k > 0 else "") + String(shape[k])
    return text + (",)" if len(shape) == 1 else ")")


def check_rows(address: Int, shape: List[Int]) raises -> Int:
    """SciPy's `_validate_interval`: the number of rows (low, high)."""
    if address == 0 or (len(shape) == 1 and shape[0] == 0):
        return 0
    if len(shape) != 2 or shape[1] != 2:
        raise Error("ValueError: `interval` must be a two-dimensional array with shape (m, 2), where m is the number of "
                    + "interval-censored values, but got shape " + _shape_text(shape))
    if rows_breaking[_ROW_NAN](address, shape[0]) > 0:
        raise Error("ValueError: `interval` must not contain nan.")
    if rows_breaking[_ROW_INFINITE](address, shape[0]) > 0:
        raise Error("ValueError: In each row in `interval`, both values must not be infinite.")
    if rows_breaking[_ROW_TURNED](address, shape[0]) > 0:
        raise Error("ValueError: In each row of `interval`, the left value must not exceed the right value.")
    return shape[0]


def check_flagged(address: Int, shape: List[Int], flags: List[Int]) raises -> Int:
    """SciPy's `_validate_x_censored`: the length of x and of its flags."""
    if len(shape) != 1:
        raise Error("ValueError: `x` must be one-dimensional.")
    if len(flags) != 1:
        raise Error("ValueError: `censored` must be one-dimensional.")
    if rows_breaking[_INFINITE](address, shape[0]) > 0:
        raise Error("ValueError: `x` must not contain nan or inf.")
    if flags[0] != shape[0]:
        raise Error("ValueError: `x` and `censored` must have the same length.")
    return shape[0]


def rows_censored(address: Int, shape: List[Int]) raises -> Int:
    """How many of the rows are censored."""
    return rows_breaking[_ROW_CENSORED](address, check_rows(address, shape))
