# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE COLUMNS AND ROWS OF A MATRIX, DENSE OR SPARSE, AND SUMS OF SHARDS (lane w1106e, 2026-12-30; docs/plans/SCIENTIFIC_COMPOSITION.md
part (d), T4): a sparse matrix in its stored values (autograd/function_rules_sparse.mojo), its unstored zeros read as zeros.

  utils.sparsefuncs.mean_variance_axis   the weighted mean and population variance of each column (or row)
  utils.sparsefuncs.min_max_axis         the least and the greatest; equal ones share
  utils.sparsefuncs.inplace_column_scale, inplace_row_scale, inplace_swap_row, inplace_swap_column   the values answered, each read at
                                         its place of the matrix given, times its scale
  utils.sparsefuncs.csc_median_axis_0    the middle value of each column, or the mean of the two
  cross_vendor.ordered_fold, parallel_training.ordered_sum_gradients   the sum of the shards (and the prefix)

REFUSED in words: a NaN among the values, more than 16,777,216 cells.

CARE: once per node, output and set of shapes; the loops are over a call's shards. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall
from autograd.function_rule_parts import COLUMNS_FIRST
from autograd.function_rule_state import RuleStatement, STATED_WHOLE
from autograd.function_rules_expr import rule_row
from autograd.function_rules_maps import _add_at, _index
from autograd.function_rules_sparse import SPARSE_MOST, sparse_args, sparse_cells, sparse_extent, sparse_lines, sparse_table

comptime COLUMN_NAMES: StaticString = """
utils.sparsefuncs.mean_variance_axis,utils.sparsefuncs.min_max_axis,utils.sparsefuncs.inplace_column_scale,utils.sparsefuncs.inplace_row_scale
utils.sparsefuncs.inplace_swap_row,utils.sparsefuncs.inplace_swap_column,utils.sparsefuncs.csc_median_axis_0
cross_vendor.ordered_fold,parallel_training.ordered_sum_gradients
"""


def columns_find(name: String) raises -> Int:
    var row = String("")
    return COLUMNS_FIRST if rule_row(COLUMN_NAMES, name, row) >= 0 else -1


def columns_words(name: String) raises -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if columns_find(name) < 0:
        return String("")
    return String(". Its rule serves the numbers of the matrix (of a sparse one the stored values), the scales and the shards")


def columns_outputs(call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]) raises:
    """The indices and offsets of a sparse answer (one output in parts: its values 1, its indices 2, its offsets 3)."""
    if not call.name.startswith("utils.sparsefuncs.inplace_") or call.output != 1:
        return
    var n = sparse_extent(call, String("X"), 0)
    if n < 1:
        return
    outputs = [STATED_WHOLE + 2, STATED_WHOLE + 3]
    dims = [[call.out_shape.count()], [n + 1]]


def columns_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The function's formula for the output asked for, -1 where these arguments have none here."""
    if call.complex:
        return -1
    ref name = call.name
    if name == "cross_vendor.ordered_fold" or name == "parallel_training.ordered_sum_gradients":
        return _shards(call, s, name == "cross_vendor.ordered_fold")
    var given = sparse_args(call, s, String("X"))
    if len(given) != 1 or given[0].rows * given[0].cols > SPARSE_MOST:
        return -1
    var a = given[0].copy()
    if name.endswith(".mean_variance_axis"):
        sparse_cells(s, a)
        var by_column = call.whole("axis", 0) == 0
        var lines = a.cols if by_column else a.rows
        var count = a.rows if by_column else a.cols
        var place = a.col if by_column else a.row
        var values = a.values
        var total = s.p.full([1], Float32(count))
        var weights = s.arg(String("weights"))
        if weights >= 0:
            if s.p.shapes[weights].count() != count:
                return -1
            var weight = _index(s.p, s.p.line(weights), [a.row if by_column else a.col], [a.count])
            values = s.p.mul(values, weight)
            total = s.total(weights)
        var mean = s.p.div(_add_at(s.p, [lines], [place], [a.count], values), total)
        if call.output == 0:
            return mean
        var squares = s.p.mul(a.values, values)
        return s.p.sub(s.p.div(_add_at(s.p, [lines], [place], [a.count], squares), total), s.p.mul(mean, mean)) if call.output == 1 else -1
    var table = sparse_table(s, a)
    if name.endswith(".min_max_axis"):
        var over: List[Int] = [0 if call.whole("axis", 0) == 0 else 1]
        if call.output == 1:
            return s.p.line(s.p.largest(table, over))
        return s.p.line(s.p.scale(s.p.largest(s.p.scale(table, Float32(-1)), over), Float32(-1))) if call.output == 0 else -1
    if name.endswith(".csc_median_axis_0"):
        var ordered = s.sorted(s.p.transpose(table))
        var upper = s.p.narrow(ordered, 1, a.rows // 2, 1)
        var lower = s.p.narrow(ordered, 1, (a.rows - 1) // 2, 1)
        return s.p.line(s.p.scale(s.p.add(lower, upper), Float32(0.5))) if call.output == 0 else -1
    # the four that answer a matrix
    var scale = s.arg(String("scale"))
    if scale >= 0:
        var by_column = name.endswith("_column_scale")
        if s.p.shapes[scale].count() != (a.cols if by_column else a.rows):
            return -1
        var across: List[Int] = [1 if by_column else a.rows, a.cols if by_column else 1]
        table = s.p.mul(table, s.p.reshape(scale, across))
        if call.output == 0 and a.dense:
            return table
    if call.output != 1 or len(s.others) != 2:
        return -1
    var count = call.out_shape.count()
    var line = sparse_lines(s, s.others[1], count)
    var column = s.others[0]
    if scale < 0:
        var rows = name.endswith("_swap_row")
        var most = a.rows if rows else a.cols
        var m = call.whole("m", 0)
        var n = call.whole("n", 0)
        m = m if m >= 0 else m + most
        n = n if n >= 0 else n + most
        var names: List[String] = [String("i"), String("m"), String("n")]
        var values: List[Int] = [line if rows else column, s.constant(Float64(m)), s.constant(Float64(n))]
        var from_there = s.formula(String("where(eq(i,m),n,where(eq(i,n),m,i))"), names, values)
        if rows:
            line = from_there
        else:
            column = from_there
    return _index(s.p, table, [line, column], [count])


def _shards(call: RuleCall, mut s: RuleStatement, fold: Bool) raises -> Int:
    var parts = s.items(String("gradients") if fold else String("parts"))
    var each = 1  # the tensors of one shard
    var which = 0
    if not fold:
        var told = call.whole_list("shard_tensors")
        if len(told) > 0:
            each = told[0]
        which = call.output - 1  # (one output in parts, a tensor each)
    elif call.output != 0:
        return -1
    if which < 0 or each < 1 or which >= each or len(parts) % each != 0:
        return -1
    var made = -1
    if fold and s.arg(String("prefix")) >= 0:
        made = s.p.line(s.arg(String("prefix")))
    var k = which
    while k < len(parts):  # small-loop(the shards)
        var one = s.p.line(parts[k])
        if s.p.shapes[one].count() != call.out_shape.count():
            return -1
        made = one if made < 0 else s.p.add(made, one)
        k += each
    return made
