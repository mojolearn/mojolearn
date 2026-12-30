# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE EXTREMES AND RANKS OF NDIMAGE AS THEIR OWN FORMULAS (lane w1106, 2026-12-29; docs/plans/SCIENTIFIC_COMPOSITION.md part (d),
T4): a filter reads, for each place of its input, a window of w = the product of its sizes values, so with W the (places, w) table
of the windows (autograd/function_rule_state.mojo):

  minimum_filter, maximum_filter (and 1d), grey_erosion, grey_dilation   the least or greatest v of each row of W
  rank_filter, median_filter, percentile_filter                          the value v at one place of each row in ascending order
  grey_opening, grey_closing, morphological_gradient, morphological_laplace, white_tophat, black_tophat   compositions of these
  minimum, maximum, extrema, median (no labels)                          one window: every element

and the answer is the mean of the row's elements that are equal to v, as a function of W: WHICH elements those are is constant
between ties and is read by comparing W with a value taken from W itself, exact, the same on every column.

A TIE. Elements equal to the one picked share its gradient equally, as torch.amax's do (function_rule_state.mojo A TIE); an element of
the 'constant' border that is equal keeps its share, which goes nowhere.

SERVED: a box window (size), one boundary mode, no origin, footprint, structure or axes; an odd size for the grey filters, whose even
window stands elsewhere; at most 2^26 windows' values. Everything else is refused in words, and so are the positions (whole).

THE COST. A backward holds the table W, places x w values; an ordinary call pays nothing.
CARE: once per node, output and set of shapes; the loops are over axes. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall, RULE_EQ
from autograd.function_rule_state import RuleStatement
from autograd.function_rules_expr import rule_row
from autograd.function_rules_maps import _counting, _index

comptime WINDOWS_FIRST = 21000

comptime WINDOW_NAMES: StaticString = """
ndimage.minimum_filter,ndimage.maximum_filter,ndimage.minimum_filter1d,ndimage.maximum_filter1d
ndimage.rank_filter,ndimage.median_filter,ndimage.percentile_filter
ndimage.grey_erosion,ndimage.grey_dilation,ndimage.grey_opening,ndimage.grey_closing
ndimage.morphological_gradient,ndimage.morphological_laplace,ndimage.white_tophat,ndimage.black_tophat
ndimage.minimum,ndimage.maximum,ndimage.extrema,ndimage.median
"""

comptime _MOST_VALUES = 67108864
#: float32 holds every whole number up to here: the most elements a place of the flat input is counted among
comptime _MOST_ELEMENTS = 16777216


def fn_windows_find(name: String) raises -> Int:
    """The rule of function `name`, -1 for a function without one here."""
    var row = String("")
    return WINDOWS_FIRST if rule_row(WINDOW_NAMES, name, row) >= 0 else -1


def fn_windows_words(name: String) raises -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if fn_windows_find(name) < 0:
        return String("")
    if name == "ndimage.minimum" or name == "ndimage.maximum" or name == "ndimage.extrema" or name == "ndimage.median":
        return String(". Its rule serves the values of the whole input, without labels")
    return String(". Its rule serves a box window (size, odd for a grey filter) and one boundary mode, without a footprint, "
                  "structure, origin or axes")


def fn_windows_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The function's formula for the output asked for, -1 where these arguments have none here."""
    var x = s.arg(String("input"))
    if call.complex or x < 0 or s.p.rank(x) < 1:
        return -1
    var name = String(call.name[byte=8:])
    if name == "minimum" or name == "maximum" or name == "extrema" or name == "median":
        return _whole(call, s, name, x)
    if (call.output != 0 or s.arg(String("footprint")) >= 0 or s.arg(String("structure")) >= 0 or s.arg(String("output")) >= 0
            or len(call.whole_list("axes")) > 0 or not _none_moved(call)):
        return -1
    var sizes = call.whole_list("size")
    var rank = s.p.rank(x)
    var lone = name.endswith("1d")
    if len(sizes) == 0 or (len(sizes) != 1 and (lone or len(sizes) != rank)):
        return -1
    var window = List[Int]()
    var axis = call.whole("axis", -1)
    if axis < 0:
        axis += rank
    for k in range(rank):  # small-loop(the input's axes: at most 8)
        var size = sizes[0] if len(sizes) == 1 else sizes[k]
        window.append((size if k == axis else 1) if lone else size)
        if window[k] < 1:
            return -1
    var grey = name.startswith("grey_") or name.startswith("morphological_") or name.endswith("tophat")
    if grey:
        for k in range(rank):  # small-loop(as above)
            if window[k] % 2 == 0:
                return -1
    var mode = call.text("mode", String("reflect"))
    if call.at("mode") >= 0 and not call.is_text("mode"):
        return -1
    var outside = call.real("cval", 0.0)
    if name == "minimum_filter" or name == "minimum_filter1d" or name == "grey_erosion":
        return _extreme(s, x, window, mode, outside, False)
    if name == "maximum_filter" or name == "maximum_filter1d" or name == "grey_dilation":
        return _extreme(s, x, window, mode, outside, True)
    if not grey:
        return _ranked(call, s, name, x, window, mode, outside)
    if name == "grey_opening" or name == "white_tophat":
        var low = _extreme(s, x, window, mode, outside, False)
        var made = _extreme(s, low, window, mode, outside, True) if low >= 0 else -1
        return s.p.sub(x, made) if name == "white_tophat" and made >= 0 else made
    if name == "grey_closing" or name == "black_tophat":
        var high = _extreme(s, x, window, mode, outside, True)
        var made = _extreme(s, high, window, mode, outside, False) if high >= 0 else -1
        return s.p.sub(made, x) if name == "black_tophat" and made >= 0 else made
    var high = _extreme(s, x, window, mode, outside, True)
    var low = _extreme(s, x, window, mode, outside, False)
    if high < 0 or low < 0:
        return -1
    if name == "morphological_gradient":
        return s.p.sub(high, low)
    return s.p.sub(s.p.add(high, low), s.p.scale(x, Float32(2)))


# ================================================================================================ the windows
def _none_moved(call: RuleCall) -> Bool:
    """No origin is given, or 0 on every axis."""
    var given = call.whole_list("origin")
    for k in range(len(given)):  # small-loop(the input's axes: at most 8)
        if given[k] != 0:
            return False
    return True


def _places_of(mut s: RuleStatement, n: Int, size: Int, mode: String, mut inside: Int) raises -> Int:
    """(n, size): the places along an axis of n that the window of each place reads, brought inside by `mode`, as whole float
    values no gradient passes; `inside`: 1 where the place was not brought in ('constant' alone; -1 for another mode); -1 for a
    mode this module does not know."""
    var row = s.p.reshape(_counting(s.p, n), [n, 1])
    var column = s.p.reshape(_counting(s.p, size), [1, size])
    var names: List[String] = [String("i"), String("k"), String("h"), String("n")]
    var at = s.formula(String("i+k-h"), names, [row, column, s.constant(Float64(size // 2)), s.constant(Float64(n))])
    var one: List[String] = [String("j"), String("n")]
    var length = s.constant(Float64(n))
    inside = -1
    if mode == "reflect" or mode == "grid-mirror":
        return s.formula(String("M=j-2*n*floor(j/(2*n)); where(lt(M,n),M,2*n-1-M)"), one, [at, length])
    if mode == "mirror":
        if n == 1:
            return s.p.full([1, size], Float32(0))
        return s.formula(String("M=j-(2*n-2)*floor(j/(2*n-2)); where(lt(M,n),M,2*n-2-M)"), one, [at, length])
    if mode == "wrap" or mode == "grid-wrap":
        return s.formula(String("j-n*floor(j/n)"), one, [at, length])
    var held = s.formula(String("where(lt(j,0),0,where(lt(j,n),j,n-1))"), one, [at, length])
    if mode == "nearest":
        return held
    if mode == "constant" or mode == "grid-constant":
        inside = s.formula(String("ge(j,0)*lt(j,n)"), one, [at, length])
        return held
    return -1


def _windows(mut s: RuleStatement, x: Int, window: List[Int], mode: String, outside: Float64) raises -> Int:
    """(places, w): the window of every place of x, row by row; -1 where this module has none."""
    var dims = s.p.dims(x)
    var rank = len(dims)
    var count = s.p.shapes[x].count()
    var width = 1
    for k in range(rank):  # small-loop(the input's axes: at most 8)
        width *= window[k]
    if count > _MOST_ELEMENTS or count * width > _MOST_VALUES:
        return -1
    # the place in the flat input of each window's element: one axis after another, (places so far, elements so far)
    var flat = -1
    var kept = -1
    var rows = 1
    var columns = 1
    for k in range(rank):  # small-loop(as above)
        var inside = -1
        var one = _places_of(s, dims[k], window[k], mode, inside)
        if one < 0:
            return -1
        var wide: List[Int] = [rows, dims[k], columns, window[k]]
        var here: List[Int] = [1, dims[k], 1, window[k]]
        rows *= dims[k]
        columns *= window[k]
        var both: List[Int] = [rows, columns]
        var step = s.p.add(s.p.full(wide, Float32(0)), s.p.reshape(one, here))
        if flat < 0:
            flat = s.p.reshape(step, both)
        else:
            var above: List[Int] = [wide[0], 1, wide[2], 1]
            var before = s.p.scale(s.p.reshape(flat, above), Float32(dims[k]))
            flat = s.p.reshape(s.p.add(before, step), both)
        if inside >= 0:
            var own = s.p.add(s.p.full(wide, Float32(0)), s.p.reshape(inside, here))
            if kept < 0:
                kept = s.p.reshape(own, both)
            else:
                var above: List[Int] = [wide[0], 1, wide[2], 1]
                kept = s.p.reshape(s.p.mul(s.p.reshape(kept, above), own), both)
    var line = s.p.line(x)
    var values = _index(s.p, line, [s.hold(flat)], [rows, columns])
    if kept < 0:
        return values
    return s.p.pick(kept, values, s.p.full([rows, columns], Float32(outside)))


def _mean_of_equal(mut s: RuleStatement, table: Int, picked: Int) raises -> Int:
    """By row, the mean of the elements of `table` that are equal to the row's `picked` (rows, 1): the value picked itself, whose
    gradient its equals share."""
    var held = s.hold(picked)
    var equal = s.p.compare(RULE_EQ, table, held)
    var total = s.p.sum(s.p.mul(equal, table), [1])
    var count = s.p.sum(equal, [1])
    return s.p.div(total, count)


def _extreme_of(mut s: RuleStatement, table: Int, largest: Bool) raises -> Int:
    if largest:
        return _mean_of_equal(s, table, s.p.largest(table, [1]))
    var turned = s.p.scale(table, Float32(-1))
    var least = s.p.scale(s.p.largest(turned, [1]), Float32(-1))
    return _mean_of_equal(s, table, least)


def _extreme(mut s: RuleStatement, x: Int, window: List[Int], mode: String, outside: Float64, largest: Bool) raises -> Int:
    var table = _windows(s, x, window, mode, outside)
    if table < 0:
        return -1
    return s.p.reshape(_extreme_of(s, table, largest), s.p.dims(x))


def _ranked(call: RuleCall, mut s: RuleStatement, name: String, x: Int, window: List[Int], mode: String,
            outside: Float64) raises -> Int:
    var width = 1
    for k in range(len(window)):  # small-loop(the input's axes: at most 8)
        width *= window[k]
    var rank = width // 2
    if name == "rank_filter":
        if call.at("rank") < 0 or call.is_text("rank"):
            return -1
        rank = call.whole("rank", 0)
        if rank < 0:
            rank += width
    elif name == "percentile_filter":
        if call.at("percentile") < 0 or call.is_text("percentile"):
            return -1
        var share = call.real("percentile", 50.0)
        if share < 0.0:
            share += 100.0
        rank = width - 1 if share == 100.0 else Int(Float64(width) * share / 100.0)
    if rank < 0 or rank >= width:
        return -1
    var table = _windows(s, x, window, mode, outside)
    if table < 0:
        return -1
    var ordered = s.sorted(s.hold(table))
    var picked = s.p.narrow(ordered, 1, rank, 1)
    return s.p.reshape(_mean_of_equal(s, table, picked), s.p.dims(x))


def _whole(call: RuleCall, mut s: RuleStatement, name: String, x: Int) raises -> Int:
    """The extremes and the median of every element."""
    if s.arg(String("labels")) >= 0 or s.arg(String("index")) >= 0 or call.at("index") >= 0:
        return -1
    var count = s.p.shapes[x].count()
    var table = s.p.reshape(x, [1, count])
    if name == "extrema":
        return _extreme_of(s, table, call.output == 1) if call.output <= 1 else -1
    if call.output != 0:
        return -1
    if name != "median":
        return _extreme_of(s, table, name == "maximum")
    if count > _MOST_ELEMENTS:
        return -1  # (a place in the order is a float32 number)
    var ordered = s.sorted(s.hold(table))
    var high = _mean_of_equal(s, table, s.p.narrow(ordered, 1, count // 2, 1))
    if count % 2 == 1:
        return high
    var low = _mean_of_equal(s, table, s.p.narrow(ordered, 1, count // 2 - 1, 1))
    return s.p.scale(s.p.add(low, high), Float32(0.5))
