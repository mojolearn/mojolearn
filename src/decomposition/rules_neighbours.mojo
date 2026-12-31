# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""FOUR FUNCTIONS OF A GRAPH OF NEIGHBOURS AS THEIR OWN FORMULAS (lanes w1106e and w1106g, 2026-12-30, and w1249, 2026-12-31;
docs/plans/SCIENTIFIC_COMPOSITION.md part (d), T4), the graph sparse in its stored values or dense; beside the graph functions
since lane w1110b, answered by decomposition/rule_rows_graphs.mojo:

  neighbors.kneighbors_graph, radius_neighbors_graph     mode='distance': each entry the distance of its two rows
  neighbors.sort_graph_by_row_values     the values, each read at its cell of the graph given
  spatial_autocorr                       Moran's I and Geary's C in X and the graph's weights; the normal p-value in X (lane w1106g)

REFUSED in words: a NaN among the values, more than 16,777,216 cells.

CARE: once per node, output and set of shapes. State: none. Unsafe memory operations: none."""
from autograd.function_rule_apart import apart_rows, rows_at
from autograd.function_rule_kit import RuleCall
from autograd.function_rule_state import RuleStatement, STATED_WHOLE, stated_checked
from autograd.function_rule_steps import _index
from autograd.rule_sparse import SPARSE_MOST, sparse_args, sparse_extent, sparse_lines, sparse_table

#: the rule's number, among those that read a matrix by its parts (autograd/function_rule_parts.mojo COLUMNS_FIRST is 21740)
comptime NEIGHBOURS_FIRST = 21741


def neighbours_find(name: String) -> Int:
    if name == "neighbors.kneighbors_graph" or name == "neighbors.radius_neighbors_graph":  # lane w1249
        return NEIGHBOURS_FIRST
    return NEIGHBOURS_FIRST if name == "neighbors.sort_graph_by_row_values" or name == "spatial_autocorr" else -1


def neighbours_words(name: String) -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if neighbours_find(name) < 0:
        return String("")
    if name == "spatial_autocorr":
        return String(". Its rule serves the statistic in X and in the weights, and the normal p-value in X; the permutations' numbers "
                      + "are counts, and the corrected p-values are an order's")
    if name != "neighbors.sort_graph_by_row_values":
        return String(". Its rule serves X, with mode='distance' and without metric_params: which rows are nearest is the search's choice")
    return String(". Its rule serves the numbers of the graph (of a sparse one the stored values), with respect to graph")


def neighbours_outputs(call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]) raises:
    """The indices and offsets of a sorted graph (one output in parts: its values 1, its indices 2, its offsets 3); the column of X
    each row of spatial_autocorr names, which a p-value reads with its statistic and the variance."""
    if call.name == "spatial_autocorr":
        if call.output < 1 or call.output > 3:
            return
        outputs = [STATED_WHOLE]
        dims = [[call.out_shape.count()]]
        if call.output == 3:
            outputs.append(1 if call.text("mode", String("moran")) == "moran" else 2)
            outputs.append(4)
            dims.append([call.out_shape.count()])
            dims.append([call.out_shape.count()])
        return
    var n: Int
    if call.name == "neighbors.sort_graph_by_row_values":
        n = sparse_extent(call, String("graph"), 0)
    else:
        var x = call.array("X")
        n = call.in_shapes[x].d[0] if x >= 0 else 0
    if call.output != 1 or n < 1 or call.out_shape.count() < 1:
        return
    outputs = [STATED_WHOLE + 2, STATED_WHOLE + 3]
    dims = [[call.out_shape.count()], [n + 1]]


def neighbours_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The function's formula for the output asked for, -1 where these arguments have none here."""
    if call.complex:
        return -1
    if call.name == "spatial_autocorr":
        return _neighbours_alike(call, s)
    if call.name != "neighbors.sort_graph_by_row_values":
        return _neighbours_apart(call, s)
    var given = sparse_args(call, s, String("graph"))
    if len(given) != 1 or given[0].rows * given[0].cols > SPARSE_MOST or call.output != 1 or len(s.others) != 2:
        return -1
    var table = sparse_table(s, given[0])
    var count = call.out_shape.count()
    var line = sparse_lines(s, s.others[1], count)
    var made = _index(s.p, table, [line, s.others[0]], [count])  # (a sorted graph's entries stay in their cells)
    stated_checked(s, made, s.answer)  # (two entries stored in one cell: the formula reads their sum)
    return made


def _neighbours_apart(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The distances of the entries a graph of nearest rows holds, each from its row to its column (lane w1249)."""
    var x = s.arg(String("X"))
    if (x < 0 or s.p.rank(x) != 2 or call.output != 1 or len(s.others) != 2 or call.at("metric_params") >= 0
            or call.text("mode", String("connectivity")) != "distance"):
        return -1
    var count = call.out_shape.count()
    var lines = s.hold(sparse_lines(s, s.others[1], count))
    var made = apart_rows(s, rows_at(s, x, lines), rows_at(s, x, s.others[0]), call.text("metric", String("minkowski")), call.real("p", 2.0))
    if made >= 0:
        stated_checked(s, made, s.answer)
    return made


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
