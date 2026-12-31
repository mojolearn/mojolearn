# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE FUNCTIONS OF sparse.csgraph IN THE EDGES' WEIGHTS (lane w1106e, 2026-12-30; docs/plans/SCIENTIFIC_COMPOSITION.md part (d), T4).
Which edges a path or a tree takes is a choice, constant between the weights where two are equally long; the numbers answered are
sums of the weights of the edges taken, and those move.

  shortest_path, dijkstra, bellman_ford,      d_j = the sum of the weights along the route found, read from the predecessors: with
  floyd_warshall, johnson, yen,               t_j the weight of the edge into j and p_j its start, t <- t + t[p], p <- p[p], as many
  construct_dist_matrix                       times as the bits of the number of nodes (pointer doubling: no walk of a path)
  minimum_spanning_tree, breadth_first_tree,  the weights of the edges answered
  depth_first_tree, reconstruct_path
  laplacian                                   D - A, normalized or not, and its diagonal
  csgraph_from_dense, csgraph_to_dense, csgraph_from_masked, csgraph_masked_from_dense, csgraph_to_masked   the weights themselves

A GRAPH is read as SciPy reads it: of a dense one a 0, an infinite or a NaN entry is no edge; of a sparse one every stored value is an
edge (its gradient is one number a stored value, the pattern fixed). directed=False takes the smaller of the two directions, half each
where they are equal. A node no path reaches has the distance inf and moves with nothing: the gradient that comes to it is dropped.
With return_predecessors=False the function is asked once more, with them.

REFUSED in words: an edge stored twice, more than 4096 nodes (the rules hold a table of nodes by nodes), a symmetrized Laplacian of a
sparse graph. Orders, components, matchings and flows of whole numbers have no derivative.

CARE: once per node, output and set of shapes; the loop is over the bits of the number of nodes. State: none. Unsafe memory
operations: none."""
from autograd.function_rule_kit import RuleCall, RULE_EQ, RULE_GE, RULE_GT, RULE_NE
from autograd.function_rule_parts import GRAPHS_FIRST
from autograd.function_rule_state import RuleStatement, STATED_WHOLE
from autograd.function_rule_steps import _add_at, _counting, _index, _spread
from autograd.rule_sparse import SparseArg, sparse_args, sparse_extent, sparse_lines, sparse_members, sparse_table
from autograd.rule_text import rule_row

comptime GRAPH_NAMES: StaticString = """
sparse.csgraph.shortest_path,sparse.csgraph.dijkstra,sparse.csgraph.bellman_ford,sparse.csgraph.floyd_warshall,sparse.csgraph.johnson
sparse.csgraph.yen,sparse.csgraph.construct_dist_matrix
sparse.csgraph.minimum_spanning_tree,sparse.csgraph.breadth_first_tree,sparse.csgraph.depth_first_tree,sparse.csgraph.reconstruct_path
sparse.csgraph.laplacian
sparse.csgraph.csgraph_from_dense,sparse.csgraph.csgraph_to_dense,sparse.csgraph.csgraph_from_masked,sparse.csgraph.csgraph_masked_from_dense,sparse.csgraph.csgraph_to_masked
"""

comptime _MOST_NODES = 4096
comptime _MOST_VALUES = 67108864


def graphs_find(name: String) raises -> Int:
    var row = String("")
    return GRAPHS_FIRST if rule_row(GRAPH_NAMES, name, row) >= 0 else -1


def graphs_words(name: String) raises -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if graphs_find(name) < 0:
        return String("")
    return String(". Its rule serves the lengths, the weights of the edges answered (`data`) and the Laplacian in the graph's weights, "
                  + "for at most 4096 nodes, with respect to whichever of csgraph and graph it takes; which edges a path or a tree takes is a choice")


def _tree(name: String) -> Bool:
    return (name.endswith(".minimum_spanning_tree") or name.endswith("_tree") or name.endswith(".reconstruct_path")
            or name.endswith(".csgraph_from_dense") or name.endswith(".csgraph_from_masked"))


def _path(name: String) -> Bool:
    return (name.endswith(".shortest_path") or name.endswith(".dijkstra") or name.endswith(".bellman_ford")
            or name.endswith(".floyd_warshall") or name.endswith(".johnson") or name.endswith(".yen"))


def _key_of(call: RuleCall) -> String:
    return String("graph") if call.array("graph") >= 0 else String("csgraph")


def graphs_outputs(call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]) raises:
    """The other outputs of the call its statement reads, and their extents."""
    var n = sparse_extent(call, _key_of(call), 0)
    if n < 1:
        return
    var count = call.out_shape.count()
    if _tree(call.name) and call.output == 1:  # (one output in parts: its values 1, its indices 2, its offsets 3)
        outputs = [STATED_WHOLE + 2, STATED_WHOLE + 3]
        dims = [[count], [n + 1]]
    elif call.name.endswith(".laplacian") and call.output == 2:  # (of two outputs: the values 2, the indices 4, the offsets 6)
        outputs = [STATED_WHOLE + 4, STATED_WHOLE + 6]
        dims = [[count], [n + 1]]
    elif _path(call.name) and call.output == 0 and call.truth("return_predecessors", False):
        outputs = [STATED_WHOLE + 1]
        if call.name.endswith(".yen"):
            dims = [[count, n]]
        else:
            dims.append(call.out_shape.dims())


def graphs_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The function's formula for the output asked for, -1 where these arguments have none here."""
    if call.complex:
        return -1
    ref name = call.name
    var given = sparse_args(call, s, _key_of(call))
    if len(given) != 1:
        return -1
    var a = given[0].copy()
    var n = a.rows
    if a.cols != n or n > _MOST_NODES:
        return -1
    if name.endswith(".csgraph_masked_from_dense"):
        return a.table if call.output == 0 and a.dense else -1
    if name.endswith(".csgraph_from_dense") or name.endswith(".csgraph_from_masked"):
        return _picked(call, s, a.table) if a.dense else -1
    var present = -1
    var weights = _weights(s, a, present)
    if name.endswith(".csgraph_to_dense") or name.endswith(".csgraph_to_masked"):
        return weights if call.output == 0 else -1  # (where there is no edge the answer is a constant)
    if name.endswith(".laplacian"):
        return _laplacian(call, s, a, weights, present)
    if not call.truth("directed", True) or name.endswith(".minimum_spanning_tree"):
        weights = _either_way(s, weights, present)
    if _tree(name):
        return _picked(call, s, weights)
    return _lengths(call, s, weights, n)


# ================================================================================================ the graph
def _weights(mut s: RuleStatement, a: SparseArg, mut present: Int) raises -> Int:
    """(n, n): the edges' weights, 0 where there is none; `present`: 1 where there is one."""
    if a.dense:
        var still = s.hold(a.table)
        var none = s.p.number(still, Float32(0))
        var finite = s.p.compare(RULE_EQ, s.p.sub(still, still), none)
        present = s.hold(s.p.mul(finite, s.p.compare(RULE_NE, still, none)))
        return s.p.pick(present, a.table, none)
    var ones = s.p.full([a.count], Float32(1))
    var times = s.hold(_add_at(s.p, [a.rows, a.cols], [a.row, a.col], [a.count], ones))
    var one = s.p.number(times, Float32(1))
    s.refuse(s.p.compare(RULE_GT, times, one), String("an edge is stored twice"))
    present = s.hold(s.least_of(times, one))
    return sparse_table(s, a)


def _either_way(mut s: RuleStatement, weights: Int, mut present: Int) raises -> Int:
    """The smaller weight of the edges i to j and j to i, whichever there are."""
    var far = s.p.number(weights, Float32(1e30))
    var there = s.p.pick(present, weights, far)
    var least = s.least_of(there, s.p.transpose(there))
    present = s.most_of(present, s.p.transpose(present))
    return s.p.pick(present, least, s.p.number(weights, Float32(0)))


def _picked(call: RuleCall, mut s: RuleStatement, table: Int) raises -> Int:
    """The table's values at the entries a csr answer stores."""
    if call.output != 1 or len(s.others) != 2:
        return -1
    var count = call.out_shape.count()
    var lines = sparse_lines(s, s.others[1], count)
    var column = s.others[0]
    return _index(s.p, table, [lines, column], [count])


# ================================================================================================ paths
def _lengths(call: RuleCall, mut s: RuleStatement, weights: Int, n: Int) raises -> Int:
    if call.output != 0:
        return -1
    var yen = call.name.endswith(".yen")
    var count = call.out_shape.count()
    var before: Int
    if call.name.endswith(".construct_dist_matrix"):
        before = s.arg(String("predecessors"))
        if before < 0:
            return -1
    elif len(s.others) == 1:
        before = s.others[0]
    else:
        var args = List[Int]()
        var members = sparse_members(call, s, [String("return_predecessors")], args)
        var called = s.p.call(call.name, args, members + ", \"return_predecessors\": true", call.out_shape.dims())
        var extents = call.out_shape.dims()
        if yen:
            extents = [count, n]
        before = s.p.values(s.p.output(called, 1, extents), True)
    var rows = s.p.shapes[before].count() // n
    if rows < 1 or rows * n > _MOST_VALUES or rows * n != s.p.shapes[before].count():
        return -1
    var table = s.hold(s.p.reshape(before, [rows, n]))
    var line = s.p.reshape(_counting(s.p, rows), [rows, 1])
    var own = _spread(s.p, s.p.reshape(_counting(s.p, n), [1, n]), [rows, n])
    var reached = s.p.compare(RULE_GE, table, s.p.number(table, Float32(0)))
    var start = s.p.pick(reached, table, own)  # (a source, and a node no path reaches, starts at itself, with length 0)
    var each = _index(s.p, weights, [start, own], [rows, n])
    var total = s.p.mul(each, reached)
    var wide = _spread(s.p, line, [rows, n])
    var span = 1
    while span < n:  # small-loop(the bits of the number of nodes: at most 12)
        total = s.p.add(total, _index(s.p, total, [wide, start], [rows, n]))
        start = _index(s.p, start, [wide, start], [rows, n])
        span *= 2
    s.loose = True
    if call.truth("unweighted", False):
        total = s.p.scale(total, Float32(0))  # (every edge counts 1, whatever its weight)
    if not yen:
        return total
    var sink = call.whole("sink", -1)
    if sink < 0 or sink >= n or rows != count:
        return -1
    return s.p.narrow(total, 1, sink, 1)


# ================================================================================================ the Laplacian
def _laplacian(call: RuleCall, mut s: RuleStatement, a: SparseArg, weights: Int, present: Int) raises -> Int:
    var n = a.rows
    var both = call.truth("symmetrized", False)
    if both and not a.dense:
        return -1
    var graph = s.p.add(weights, s.p.transpose(weights)) if both else weights
    var off = s.p.mul(graph, s.p.pattern(n, RULE_NE))
    var by_rows = call.truth("use_out_degree", False)
    var degrees = s.p.reshape(s.p.sum(off, [1 if by_rows else 0]), [n])
    var normed = call.truth("normed", False)
    var some = s.hold(s.p.compare(RULE_NE, degrees, s.p.number(degrees, Float32(0))))
    if normed:
        # (a node without edges stays 0 whatever moves; one whose stored weights add up to 0 leaves it with the smallest change)
        var there = s.most_of(present, s.p.transpose(present)) if both else present
        var edges = s.p.mul(there, s.p.pattern(n, RULE_NE))
        var touched = s.p.reshape(s.p.sum(edges, [1 if by_rows else 0]), [n])
        s.refuse(s.formula(String("gt(t,0)*(1-s)"), [String("t"), String("s")], [touched, some]),
                 String("the weights at a node add up to 0, where the normalized Laplacian jumps"))
    var roots = degrees
    if normed:
        var ones = s.p.number(degrees, Float32(1))
        roots = s.p.sqrt(s.p.pick(some, degrees, ones))
    if call.output == 1:
        return roots
    var unit = s.p.pattern(n, RULE_EQ)
    var made: Int
    if normed:
        var scaled = s.p.div(s.p.div(off, s.p.reshape(roots, [n, 1])), s.p.reshape(roots, [1, n]))
        made = s.p.sub(s.p.mul(unit, some), scaled)
    else:
        made = s.p.sub(s.p.mul(unit, degrees), off)
    if a.dense:
        return made if call.output == 0 else -1
    if call.output != 2 or len(s.others) != 2:
        return -1
    var count = call.out_shape.count()
    var lines = sparse_lines(s, s.others[1], count)
    var column = s.others[0]
    return _index(s.p, made, [lines, column], [count])
