# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE COLUMNS AND ROWS OF A MATRIX, DENSE OR SPARSE, AND SUMS OF SHARDS (lane w1106e, 2026-12-30; docs/plans/SCIENTIFIC_COMPOSITION.md
part (d), T4): a sparse matrix in its stored values (autograd/function_rules_sparse.mojo), its unstored zeros read as zeros.

  utils.sparsefuncs.mean_variance_axis   the weighted mean and population variance of each column (or row)
  utils.sparsefuncs.min_max_axis         the least and the greatest; equal ones share
  utils.sparsefuncs.inplace_column_scale, inplace_row_scale, inplace_swap_row, inplace_swap_column   the values answered, each read at
                                         its place of the matrix given, times its scale
  utils.sparsefuncs.csc_median_axis_0    the middle value of each column, or the mean of the two
  utils.sparsefuncs.incr_mean_variance_axis   the same mean and variance added to those so far, in the rows, the weights and what was so far
  neighbors.sort_graph_by_row_values     the values, each read at its cell of the graph given
  spatial_autocorr                       Moran's I and Geary's C in X and the graph's weights; the normal p-value in X (lane w1106g)
  cross_vendor.ordered_fold, parallel_training.ordered_sum_gradients   the sum of the shards (and the prefix)

REFUSED in words: a NaN among the values, more than 16,777,216 cells.

CARE: once per node, output and set of shapes; the loops are over a call's shards. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall
from autograd.function_rule_parts import COLUMNS_FIRST
from autograd.function_rule_state import RuleStatement, STATED_WHOLE
from autograd.function_rules_expr import rule_row
from autograd.function_rules_maps import _add_at, _index
from autograd.function_rules_sparse import (
    SPARSE_MOST, SparseArg, sparse_args, sparse_cells, sparse_extent, sparse_lines, sparse_table,
)

comptime COLUMN_NAMES: StaticString = """
utils.sparsefuncs.mean_variance_axis,utils.sparsefuncs.min_max_axis,utils.sparsefuncs.inplace_column_scale,utils.sparsefuncs.inplace_row_scale
utils.sparsefuncs.inplace_swap_row,utils.sparsefuncs.inplace_swap_column,utils.sparsefuncs.csc_median_axis_0
utils.sparsefuncs.incr_mean_variance_axis,neighbors.sort_graph_by_row_values,spatial_autocorr
cross_vendor.ordered_fold,parallel_training.ordered_sum_gradients
"""


def columns_find(name: String) raises -> Int:
    var row = String("")
    return COLUMNS_FIRST if rule_row(COLUMN_NAMES, name, row) >= 0 else -1


def columns_words(name: String) raises -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if columns_find(name) < 0:
        return String("")
    if name == "spatial_autocorr":
        return String(". Its rule serves the statistic in X and in the weights, and the normal p-value in X; the permutations' numbers "
                      + "are counts, and the corrected p-values are an order's")
    return String(". Its rule serves the numbers of the matrix (of a sparse one the stored values), the scales and the shards")


def columns_outputs(call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]) raises:
    """The indices and offsets of a sparse answer (one output in parts: its values 1, its indices 2, its offsets 3)."""
    if call.name == "spatial_autocorr" and call.output >= 1 and call.output <= 3:
        # the column of X each row names; a p-value also reads its statistic and the variance
        outputs = [STATED_WHOLE]
        dims = [[call.out_shape.count()]]
        if call.output == 3:
            outputs.append(1 if call.text("mode", String("moran")) == "moran" else 2)
            outputs.append(4)
            dims.append([call.out_shape.count()])
            dims.append([call.out_shape.count()])
        return
    var sorts = call.name == "neighbors.sort_graph_by_row_values"
    if not (sorts or call.name.startswith("utils.sparsefuncs.inplace_")) or call.output != 1:
        return
    var n = sparse_extent(call, String("graph") if sorts else String("X"), 0)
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
    if name == "spatial_autocorr":
        return _neighbours_alike(call, s)
    var given = sparse_args(call, s, String("graph") if name.startswith("neighbors.") else String("X"))
    if len(given) != 1 or given[0].rows * given[0].cols > SPARSE_MOST:
        return -1
    var a = given[0].copy()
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
    if scale < 0 and not name.startswith("neighbors."):  # (a sorted graph's entries stay in their cells)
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


def _neighbours_alike(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """Moran's I = n / S sum w_ij z_i z_j / sum z^2, or Geary's C = (n - 1) / (2 S) sum w_ij (x_i - x_j)^2 / sum z^2, S the weights'
    sum, of the columns the rows name; its normal p-value moves with it by the normal density, the graph's variance held."""
    var x = s.arg(String("X"))
    if x < 0 or s.p.rank(x) != 2 or call.output < 1 or call.output > 3 or len(s.others) < 1:
        return -1
    var graph = sparse_args(call, s, String("connectivities"))
    var n = s.p.dim(x, 0)
    var f = s.p.dim(x, 1)
    if len(graph) != 1 or graph[0].rows != n or graph[0].cols != n or n * n > SPARSE_MOST or n < 2:
        return -1
    var moran = call.text("mode", String("moran")) == "moran"
    if call.output != 3 and call.output != (1 if moran else 2):
        return -1
    var w = sparse_table(s, graph[0])
    if call.truth("transformation", True):
        var size = s.p.sum(s.p.abs(w), [1])
        w = s.formula(String("w/where(eq(s,0),1,s)"), [String("w"), String("s")], [w, size])
    var z = s.p.sub(x, s.mean(x, [0]))
    var squares = s.p.sum(s.p.mul(z, z), [0])
    var whole = s.p.reshape(s.total(w), [1, 1])
    var products = s.p.sum(s.p.mul(z, s.p.matmul(w, z)), [0])  # (1, f)
    var names: List[String] = [String("p"), String("q"), String("s")]
    var made: Int
    if moran:
        made = s.p.scale(s.formula(String("p/(q*s)"), names, [products, squares, whole]), Float32(n))
    else:
        # sum w_ij (z_i - z_j)^2 = sum (rows' + columns' weights) z^2 - 2 sum w_ij z_i z_j
        var both = s.p.add(s.p.sum(w, [1]), s.p.transpose(s.p.sum(w, [0])))
        names.append(String("d"))
        var ends = s.p.sum(s.p.mul(both, s.p.mul(z, z)), [0])
        made = s.p.scale(s.formula(String("(d-2*p)/(q*s)"), names, [products, squares, whole, ends]), Float32(0.5 * Float64(n - 1)))
    var many = call.out_shape.count()
    var column = s.p.line(s.others[0])
    made = _index(s.p, s.p.reshape(made, [f]), [column], [many])
    if call.output != 3:
        return made
    if len(s.others) != 3 or s.wants(String("connectivities")) or s.wants(String("connectivities.data")):
        return -1
    var expected = -1.0 / Float64(n - 1) if moran else 1.0
    var side = call.text("alternative", String(""))
    var slope = String("G=(k-m)/sqrt(v); 0-0.3989422804014327*exp(-0.5*G*G)/sqrt(v)*")
    if side == "less":
        slope += "(0-1)"
    elif side == "greater":
        slope += "1"
    else:
        slope += "sign(k-m)*2" if side == "two-sided" or call.truth("two_tailed", False) else "sign(k-m)"
    var each = s.formula(slope, [String("k"), String("m"), String("v")],
                         [s.p.line(s.others[1]), s.constant(expected), s.p.line(s.others[2])])
    return s.along(s.p.line(s.answer), made, each)
