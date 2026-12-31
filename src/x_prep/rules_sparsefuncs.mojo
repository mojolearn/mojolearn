# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE COLUMNS AND ROWS OF A MATRIX, DENSE OR SPARSE (lane w1106e, 2026-12-30; docs/plans/SCIENTIFIC_COMPOSITION.md part (d), T4): a
sparse matrix in its stored values (autograd/rule_sparse.mojo), its unstored zeros read as zeros. Beside utils.sparsefuncs since
lane w1110b, answered by x_prep/rule_rows_utils.mojo (what it held of graphs: decomposition/rules_neighbours.mojo; of shards:
training/rules_shards.mojo).

  utils.sparsefuncs.mean_variance_axis   the weighted mean and population variance of each column (or row)
  utils.sparsefuncs.min_max_axis         the least and the greatest; equal ones share
  utils.sparsefuncs.inplace_column_scale, inplace_row_scale, inplace_swap_row, inplace_swap_column   the values answered, each read at
                                         its place of the matrix given, times its scale
  utils.sparsefuncs.count_nonzero        with sample_weight, the sum of the weights of the rows' values that are not 0
  utils.sparsefuncs.csc_median_axis_0    the middle value of each column, or the mean of the two
  utils.sparsefuncs.incr_mean_variance_axis   the same mean and variance added to those so far, in the rows, the weights and what was so far

REFUSED in words: a NaN among the values, more than 16,777,216 cells.

CARE: once per node, output and set of shapes. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall, RULE_NE
from autograd.function_rule_parts import COLUMNS_FIRST
from autograd.function_rule_state import RuleStatement, STATED_WHOLE, stated_beside, stated_checked
from autograd.function_rule_steps import _add_at, _index
from autograd.rule_sparse import (
    SPARSE_MOST, SparseArg, sparse_args, sparse_cells, sparse_extent, sparse_lines, sparse_table,
)
from autograd.rule_text import rule_row

comptime COLUMN_NAMES: StaticString = """
utils.sparsefuncs.mean_variance_axis,utils.sparsefuncs.min_max_axis,utils.sparsefuncs.inplace_column_scale,utils.sparsefuncs.inplace_row_scale
utils.sparsefuncs.inplace_swap_row,utils.sparsefuncs.inplace_swap_column,utils.sparsefuncs.csc_median_axis_0
utils.sparsefuncs.incr_mean_variance_axis,utils.sparsefuncs.count_nonzero
"""


def columns_find(name: String) raises -> Int:
    var row = String("")
    return COLUMNS_FIRST if rule_row(COLUMN_NAMES, name, row) >= 0 else -1


def columns_words(name: String) raises -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if columns_find(name) < 0:
        return String("")
    if name == "utils.sparsefuncs.count_nonzero":
        return String(". Its rule serves sample_weight: which values are not 0 is a count")
    return String(". Its rule serves the numbers of the matrix (of a sparse one the stored values), the scales, the weights and the "
                  + "means and variances so far, with respect to whichever of X, scale, weights, last_mean and last_var it takes")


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
    """The function's formula for the output asked for, -1 where these arguments have none here; an argument the output does not
    move with (the data so far, in a count of rows) has the gradient 0."""
    var made = _formula_of(call, s)
    if made < 0:
        return -1
    for k in range(len(call.array_keys)):  # small-loop(the node's array arguments)
        if call.array_keys[k] == "X" or call.array_keys[k] == "X.data":
            # (the functions leave a NaN out of the counts, which the formulas do not)
            var held = s.hold(s.given[k])
            s.refuse(s.p.compare(RULE_NE, held, held), String("a value is not a number"))
    if call.name.startswith("utils.sparsefuncs.inplace_"):
        stated_checked(s, made, s.answer)  # (an entry stored twice: the formula reads the cell, the sum of the two)
    return stated_beside(s, made)


def _formula_of(call: RuleCall, mut s: RuleStatement) raises -> Int:
    if call.complex:
        return -1
    ref name = call.name
    var given = sparse_args(call, s, String("X"))
    if len(given) != 1 or given[0].rows * given[0].cols > SPARSE_MOST:
        return -1
    var a = given[0].copy()
    if name.endswith(".count_nonzero"):  # lane w1249: the weights of the rows whose values are not 0
        var weights = s.arg(String("sample_weight"))
        if weights < 0 or s.p.shapes[weights].count() != a.rows or call.output != 0 or s.wants(String("X")) or s.wants(String("X.data")):
            return -1
        var there = s.hold(s.p.compare(RULE_NE, sparse_table(s, a), s.p.full([1, 1], Float32(0))))
        var each = s.p.mul(there, s.p.reshape(weights, [a.rows, 1]))
        if call.at("axis") < 0:
            return s.total(each)
        var axis = call.whole("axis", 0)
        return s.p.line(s.p.sum(each, [axis if axis >= 0 else axis + 2]))
    if name.endswith(".incr_mean_variance_axis"):
        return _added(call, s, a)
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


def _added(call: RuleCall, mut s: RuleStatement, given: SparseArg) raises -> Int:
    """The mean and the population variance of the data so far (n1 rows, m1, v1) with X's own (n2, m2, v2) added:
    m = (n1 m1 + n2 m2) / (n1 + n2), v = (n1 v1 + n2 v2 + n1 n2 (m1 - m2)^2 / (n1 + n2)) / (n1 + n2)."""
    var a = given.copy()
    sparse_cells(s, a)
    var by_column = call.whole("axis", 0) == 0
    var lines = a.cols if by_column else a.rows
    var count = a.rows if by_column else a.cols
    var place = a.col if by_column else a.row
    var last_mean = s.arg(String("last_mean"))
    var last_var = s.arg(String("last_var"))
    if last_mean < 0 or last_var < 0 or s.p.shapes[last_mean].count() != lines or s.p.shapes[last_var].count() != lines or call.output > 2:
        return -1
    var before = s.p.line(s.number_or(call, String("last_n"), 0.0))
    var more = s.p.full([1], Float32(count))
    var values = a.values
    var weights = s.arg(String("weights"))
    if weights >= 0:
        if s.p.shapes[weights].count() != count:
            return -1
        more = s.total(weights)
        values = s.p.mul(values, _index(s.p, s.p.line(weights), [a.row if by_column else a.col], [a.count]))
    var every = s.p.add(before, more)
    if call.output == 2:
        return s.p.add(every, s.p.full([call.out_shape.count()], Float32(0)))
    var mean = s.p.div(_add_at(s.p, [lines], [place], [a.count], values), more)
    var names: List[String] = [String("a"), String("b"), String("m"), String("o")]
    var numbers: List[Int] = [before, more, mean, s.p.line(last_mean)]
    if call.output == 0:
        return s.formula(String("(a*o+b*m)/(a+b)"), names, numbers)
    var squares = s.p.div(_add_at(s.p, [lines], [place], [a.count], s.p.mul(a.values, values)), more)
    names.append(String("q"))
    names.append(String("v"))
    numbers.append(squares)
    numbers.append(s.p.line(last_var))
    return s.formula(String("(a*v+b*(q-m*m)+a*b*(m-o)*(m-o)/(a+b))/(a+b)"), names, numbers)
