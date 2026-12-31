# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DISTANCES TO THE ROWS A SEARCH FOUND, AND THE GRAPHS MADE OF THEM, AS THEIR OWN FORMULAS, over autograd/
function_rule_state.mojo; answered by decomposition/rule_rows_graphs.mojo:

  refine, knn_graph      distances: |q - x_j|^2, |q - x_j| or q' x_j of the rows j the function answers
  neighbors_graph        distances: |x_i - x_j|; connectivities: UMAP's memberships. With d_ij the distances of row i to its neighbours,
                         r_i the distance to the nearest that is not at 0 (local_connectivity counts on from there) and
                         m_ij = exp(-(d_ij - r_i) / s_i), 1 at or below r_i, s_i solves sum_j m_ij = log2(n_neighbors). By the
                         implicit function theorem, u_ij = d_ij - r_i: ds_i = s_i (sum_j m_ij du_ij) / (sum_j m_ij u_ij). Then a
                         weight is t (a + b - a b) + (1 - t) a b of the two directions
  spatial_neighbors      distances: |x_i - x_j| of the edges. Its connectivities (1, or a share of counts) and a grid's distances
                         (ring numbers) are step functions of the coordinates: no rule

WHICH ROWS ARE FOUND is a search: constant between two orders of the distances. Two rows at one place have the distance 0, whose
slope is taken as 0. A place no row filled (refine: the number -1) holds no number and moves with nothing.

THE CHECK: where a formula does not give the function's own answer to 0.002 of its size, the backward is refused in words.

CARE: once per node, output and set of shapes. A distance costs one gather of rows; the memberships 32 halvings of the interval that
holds s_i, on the table (rows, neighbours), in the backward alone. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall, RULE_EQ, RULE_GE
from autograd.function_rule_rows import _column
from autograd.function_rule_state import RuleStatement, STATED_WHOLE, stated_checked
from autograd.function_rule_steps import _add_at, _counting, _index, _spread
from autograd.rule_sparse import SPARSE_MOST, sparse_args, sparse_extent, sparse_lines, sparse_table

comptime FOUND_ROWS_RULE = 22313

comptime _MOST_VALUES = 67108864


def found_rows_find(name: String) -> Int:
    """The rule of function `name`, -1 for a function without one here."""
    var found = name == "refine" or name == "knn_graph" or name == "neighbors_graph" or name == "spatial_neighbors"
    return FOUND_ROWS_RULE if found else -1


def found_rows_words(name: String) -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if name == "refine":
        return String(". Its rule serves dataset and queries; which rows are kept is a decision")
    if name == "knn_graph" or name == "neighbors_graph":
        return String(". Its rule serves X; which rows are found is a decision")
    if name == "spatial_neighbors":
        return String(". Its rule serves coords, for the distances of points that are not a grid's; which points are joined is a decision")
    return String("")


def found_rows_outputs(call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]) raises:
    """The rows found: the numbers beside the distances, or a sparse graph's columns and offsets (of two outputs in parts the values
    are 2 and 3, the columns 4 and 5, the offsets 6 and 7)."""
    if call.name == "refine" or call.name == "knn_graph":
        if call.output == 0:
            outputs = [STATED_WHOLE + 1]
            dims = [call.out_shape.dims()]
        return
    var n = sparse_extent(call, String("X") if call.name == "neighbors_graph" else String("coords"), 0)
    if n < 1 or (call.output != 2 and call.output != 3):
        return
    var count = call.out_shape.count()
    outputs = [STATED_WHOLE + call.output + 2, STATED_WHOLE + call.output + 4]
    dims = [[count], [n + 1]]
    if call.name == "neighbors_graph" and call.output == 3:
        # (the memberships are made of the distances' own rows: n_neighbors less the row itself)
        outputs.append(STATED_WHOLE + 4)
        dims.append([n * (call.whole("n_neighbors", 15) - 1)])


def found_rows_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The formula of the output asked for, -1 where these arguments have none here."""
    if call.complex:
        return -1
    if call.name == "refine" or call.name == "knn_graph":
        return _listed(call, s)
    var given = sparse_args(call, s, String("X") if call.name == "neighbors_graph" else String("coords"))
    if len(given) != 1 or (call.output != 2 and call.output != 3) or len(s.others) < 2:
        return -1
    var n = given[0].rows
    if n * given[0].cols > SPARSE_MOST:
        return -1
    if call.name == "spatial_neighbors" and (call.output == 2 or call.text("coord_type", String("generic")) == "grid"):
        return -1  # (ones, shares of counts, ring numbers: step functions of the coordinates)
    var x = sparse_table(s, given[0])
    var count = call.out_shape.count()
    var line = sparse_lines(s, s.others[1], count)
    if call.name == "neighbors_graph" and call.output == 3:
        return _memberships(call, s, x, line, s.others[0], count)
    if count * given[0].cols > _MOST_VALUES:
        return -1
    var from_row = _index(s.p, x, [line], [count])
    var to_row = _index(s.p, x, [s.others[0]], [count])
    var made = s.p.line(_length(s, s.p.sub(from_row, to_row), 1))
    stated_checked(s, made, s.answer)
    return made


def _length(mut s: RuleStatement, apart: Int, axis: Int) raises -> Int:
    """The Euclidean length along `axis`, 0 with the slope 0 where two rows are one."""
    return s.formula(String("where(gt(q,0),sqrt(where(gt(q,0),q,1)),0)"), [String("q")], [s.p.sum(s.p.mul(apart, apart), [axis])])


def _listed(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The distances of (rows, k) rows found."""
    var refined = call.name == "refine"
    var x: Int
    var q: Int
    if refined:
        x = s.arg(String("dataset"))
        q = s.arg(String("queries"))
    else:
        var given = sparse_args(call, s, String("X"))
        if len(given) != 1:
            return -1
        x = sparse_table(s, given[0])
        q = x
    if x < 0 or q < 0 or call.output != 0 or call.out_shape.ndim != 2 or len(s.others) != 1:
        return -1
    var m = call.out_shape.d[0]
    var k = call.out_shape.d[1]
    var d = s.p.dim(x, 1)
    if m * k * d > _MOST_VALUES or s.p.dim(q, 0) != m:
        return -1
    var ids = s.p.reshape(s.others[0], [m, k])
    var filled = s.hold(s.p.compare(RULE_GE, ids, s.p.full([1, 1], Float32(0))))  # (a place no row filled holds -1)
    var rows = _index(s.p, x, [s.hold(s.p.pick(filled, ids, s.p.full([1, 1], Float32(0))))], [m, k])
    var query = s.p.reshape(q, [m, 1, d])
    var metric = call.text("metric", String("sqeuclidean"))
    var made: Int
    if metric == "inner_product":
        made = s.p.sum(s.p.mul(query, rows), [2])
    else:
        var apart = s.p.sub(query, rows)
        made = _length(s, apart, 2) if metric == "euclidean" else s.p.sum(s.p.mul(apart, apart), [2])
    var known = s.p.reshape(s.answer, [m, k])
    made = s.p.reshape(made, [m, k])
    s.loose = True  # (a place no row filled holds an infinity)
    s.refuse(s.formula(String("where(f,1-le(abs(a-b),0.002*abs(b)+0.00001),0)"), [String("f"), String("a"), String("b")],
                       [filled, s.hold(made), known]), String("the formula does not give the function's answer in float32"))
    return s.p.pick(filled, made, known)


def _memberships(call: RuleCall, mut s: RuleStatement, x: Int, line: Int, column: Int, count: Int) raises -> Int:
    """The values of UMAP's symmetric graph (umap/graph.mojo `fuzzy_simplicial_graph`) at its stored cells (`line`, `column`)."""
    var n = s.p.dim(x, 0)
    var d = s.p.dim(x, 1)
    var m = call.whole("n_neighbors", 15) - 1  # (the row itself is one of n_neighbors)
    var mix = call.real("set_op_mix_ratio", 1.0)
    var near = call.real("local_connectivity", 1.0)
    if m < 1 or len(s.others) != 3 or n * n > SPARSE_MOST or n * m * d > _MOST_VALUES:
        return -1
    var ids = s.p.reshape(s.others[2], [n, m])
    var far = _length(s, s.p.sub(s.p.reshape(x, [n, 1, d]), _index(s.p, x, [ids], [n, m])), 2)
    var apart = s.p.reshape(far, [n, m])  # (each row ascending)
    # rho: the distance of the neighbour that local_connectivity counts to, among those that are not at 0
    var still = s.hold(apart)
    var none = s.hold(s.p.sum(s.p.compare(RULE_EQ, still, s.p.full([1, 1], Float32(0))), [1]))  # (n, 1)
    var step = Int(near)
    var part = near - Float64(step)
    var names: List[String] = [String("z"), String("i"), String("m")]
    var low_at = s.hold(s.formula(String("where(gt(z+i,m-1),m-1,z+i)"), names, [none, s.constant(Float64(max(step - 1, 0))), s.constant(Float64(m))]))
    var last = s.p.narrow(apart, 1, m - 1, 1)
    var low = s.picked(apart, s.p.reshape(low_at, [n, 1]))
    var rho = low
    if step == 0:
        rho = s.p.scale(low, Float32(part))
    elif part > 1e-5:
        var high_at = s.hold(s.formula(String("where(gt(z+i,m-1),m-1,z+i)"), names, [none, s.constant(Float64(step)), s.constant(Float64(m))]))
        var high = s.picked(apart, s.p.reshape(high_at, [n, 1]))
        rho = s.p.add(low, s.p.scale(s.p.sub(high, low), Float32(part)))
    var enough = s.hold(s.formula(String("ge(m-z,l)"), [String("m"), String("z"), String("l")], [s.constant(Float64(m)), none, s.constant(near)]))
    rho = s.p.pick(enough, rho, last)
    var u = s.p.sub(apart, rho)
    # sigma: the root of the memberships' sum, by halving; nothing of it is differentiated here
    var beyond = s.hold(s.formula(String("where(gt(u,0),u,0)"), [String("u")], [u]))
    var over = s.hold(s.formula(String("gt(u,0)"), [String("u")], [u]))
    var spread = s.p.largest(beyond, [1])
    var target = s.p.full([1, 1], Float32(_log2(Float64(m + 1))))
    # (all but one neighbour at the greatest distance would have to share the target: no root lies above 8 times it, for m >= 2)
    var top = s.p.add(s.p.scale(spread, Float32(8)), s.p.full([1, 1], Float32(1e-30)))
    var bottom = s.p.full([n, 1], Float32(0))
    var each: List[String] = [String("u"), String("s"), String("o")]
    for _ in range(32):  # small-loop(the halvings of one interval: float32 has 24 bits)
        var middle = s.hold(s.p.scale(s.p.add(bottom, top), Float32(0.5)))
        var total = s.p.sum(s.formula(String("where(o,exp(0-u/s),1)"), each, [beyond, middle, over]), [1])
        var above = s.p.compare(RULE_GE, total, target)
        top = s.hold(s.p.pick(above, middle, top))
        bottom = s.hold(s.p.pick(above, bottom, middle))
    var sigma = s.hold(s.p.scale(s.p.add(bottom, top), Float32(0.5)))
    var weight = s.hold(s.formula(String("where(o,exp(0-u/s),1)"), each, [beyond, sigma, over]))
    # the implicit derivative: ds = s (sum m du) / (sum m u), over the neighbours beyond rho
    var pulled = s.p.sum(s.p.mul(s.p.mul(weight, over), u), [1])
    var slope = s.hold(s.formula(String("where(gt(e,0),s/where(gt(e,0),e,1),0)"), [String("s"), String("e")], [sigma, pulled]))
    var moving = s.along(sigma, pulled, slope)
    var member = s.formula(String("where(o,exp(0-u/s),1)"), each, [u, moving, over])
    var lines = _spread(s.p, _column(s, _counting(s.p, n)), [n, m])
    var directed = _add_at(s.p, [n, n], [lines, ids], [n, m], member)
    var a = _index(s.p, directed, [line, column], [count])
    var b = _index(s.p, directed, [column, line], [count])
    var made = s.formula(String("t*(a+b-a*b)+(1-t)*a*b"), [String("a"), String("b"), String("t")], [a, b, s.constant(mix)])
    stated_checked(s, made, s.answer, "0.0005")
    return made


def _log2(x: Float64) -> Float64:
    """log2 of a whole number of neighbours, by the squarings of its fraction: a host number of the rule's text."""
    var whole = 0.0
    var y = x
    while y >= 2.0:  # small-loop(the bits of a count)
        y = y * 0.5
        whole += 1.0
    var share = 0.5
    for _ in range(40):  # small-loop(the bits of the fraction)
        y = y * y
        if y >= 2.0:
            y = y * 0.5
            whole += share
        share = share * 0.5
    return whole
