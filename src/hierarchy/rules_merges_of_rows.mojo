# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE HEIGHTS OF A TREE OF MERGES AS FORMULAS OF THE ROWS (lane w1249, 2026-12-31; docs/plans/SCIENTIFIC_COMPOSITION.md parts (d) and (f)):
cluster.ward_tree and cluster.linkage_tree's distances (hierarchy/rule_rows_hierarchy.mojo), AgglomerativeClustering.distances_ through its
fit, and the distance of each row to its k-th nearest that HDBSCAN starts from (hierarchy/rule_rows_merges.mojo). Which clusters merge is
constant between the distances at which the order of two merges changes; the merges are the answer's own (children). With u and v the
shares of the rows in the two clusters of a merge, a and b their sizes, D the rows' distances:

  ward        h = sqrt(2 a b / (a + b)) |u X - v X|, the clusters' middles
  average     h = u D v'
  complete    the greatest of D between the two clusters
  single      the least of them

cluster.hierarchy's heights are formulas of the distances given (hierarchy/rules_heights.mojo); here the rows are given, and ward's need
no table of distances. A distance two pairs share is shared between them. At most 256 rows: the shares of a merge need those of the
merges before it, a step each.

CARE: once per node, output and set of shapes; the loop is over the merges. State: none. Unsafe memory operations: none."""
from autograd.function_rule_apart import apart_table
from autograd.function_rule_kit import RuleCall, RULE_EQ, RULE_GT
from autograd.function_rule_rows import _ranked
from autograd.function_rule_state import RuleStatement, STATED_WHOLE, stated_checked
from autograd.function_rule_steps import _index

comptime ROW_MERGES_RULE = 22343

comptime _MOST_ROWS = 256
comptime _FAR = 1e30


def row_merges_find(name: String) -> Int:
    return ROW_MERGES_RULE if name == "cluster.ward_tree" or name == "cluster.linkage_tree" else -1


def row_merges_words(name: String) -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if row_merges_find(name) < 0:
        return String("")
    return String(". Its rule serves X, the distances of the merges (return_distance=True) of at most 256 rows: which clusters merge is a ") + (
        "choice, held constant")


def row_merges_outputs(call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]) raises:
    """The merges the call itself answered."""
    if call.output == 4 and call.out_shape.ndim == 1 and call.out_shape.d[0] >= 1:
        outputs.append(STATED_WHOLE)
        dims.append([call.out_shape.d[0], 2])


def row_merges_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The function's formula for the distances, -1 where these arguments have none here."""
    var x = s.arg(String("X"))
    if call.complex or call.output != 4 or x < 0 or len(s.others) != 1 or s.wants(String("connectivity")):
        return -1
    var linkage = String("ward")
    if call.name != "cluster.ward_tree":
        linkage = call.text("linkage", String("complete"))
    return merges_of_rows(s, x, s.others[0], linkage, call.text("affinity", String("euclidean")))


def merges_of_rows(mut s: RuleStatement, x: Int, children: Int, linkage: String, metric: String) raises -> Int:
    """(merges): the height of each merge `children` (merges, 2) of the rows x (n, d)."""
    if s.p.rank(x) != 2:
        return -1
    var n = s.p.dim(x, 0)
    var merges = s.p.dim(children, 0)
    if n > _MOST_ROWS or merges < 1 or merges >= n:
        return -1
    var ward = linkage == "ward"
    if not ward and linkage != "average" and linkage != "complete" and linkage != "single":
        return -1
    if ward and metric != "euclidean" and metric != "l2":
        return -1
    var far = -1
    if not ward:
        far = apart_table(s, x, x, metric, 2.0)
        if far < 0:
            return -1
    # by cluster: which rows it has (1 each), and how many
    var members = s.p.pattern(n, RULE_EQ)
    var sizes = s.p.full([n, 1], Float32(1))
    var firsts = List[Int]()
    var seconds = List[Int]()
    var first_sizes = List[Int]()
    var second_sizes = List[Int]()
    var held = s.hold(children)
    for i in range(merges):  # driver-loop: over the merges, each of which reads the clusters of the ones before it
        var line = s.p.narrow(held, 0, i, 1)
        var a = s.p.reshape(s.p.narrow(line, 1, 0, 1), [1])
        var b = s.p.reshape(s.p.narrow(line, 1, 1, 1), [1])
        var u = _index(s.p, members, [a], [1])  # (1, n)
        var v = _index(s.p, members, [b], [1])
        var na = _index(s.p, sizes, [a], [1])
        var nb = _index(s.p, sizes, [b], [1])
        firsts.append(u)
        seconds.append(v)
        first_sizes.append(na)
        second_sizes.append(nb)
        if i + 1 < merges:
            members = s.p.join([members, s.p.add(u, v)], 0)
            sizes = s.p.join([sizes, s.p.add(na, nb)], 0)
    var u = s.hold(s.p.join(firsts, 0))  # (merges, n)
    var v = s.hold(s.p.join(seconds, 0))
    var a = s.hold(s.p.join(first_sizes, 0))  # (merges, 1)
    var b = s.hold(s.p.join(second_sizes, 0))
    var made: Int
    if ward:
        var apart = s.p.sub(s.p.div(s.p.matmul(u, x), a), s.p.div(s.p.matmul(v, x), b))
        var squares = s.p.sum(s.p.mul(apart, apart), [1])
        made = s.formula(String("Q=2*a*b/(a+b)*q; where(gt(Q,0),sqrt(where(gt(Q,0),Q,1)),0)"), [String("a"), String("b"), String("q")],
                         [a, b, squares])
    elif linkage == "average":
        made = s.p.div(s.p.sum(s.p.mul(s.p.matmul(u, far), v), [1]), s.p.mul(a, b))
    else:
        # the greatest between the clusters, or the least as the greatest of what is taken off
        var side = Float32(1) if linkage == "complete" else Float32(-1)
        var values = s.p.reshape(s.p.scale(far, side), [1, n, n])
        var between = s.p.mul(s.p.reshape(u, [merges, n, 1]), s.p.reshape(v, [merges, 1, n]))
        if merges * n * n > 67108864:
            return -1
        var none = s.p.full([1, 1, 1], Float32(-_FAR))
        var pairs = s.p.pick(s.p.compare(RULE_GT, between, s.p.full([1, 1, 1], Float32(0))), values, none)
        made = s.p.scale(s.p.largest(s.p.reshape(pairs, [merges, n * n]), [1]), side)
    var line = s.p.line(made)
    stated_checked(s, line, s.answer)
    return line


def core_distances(call: RuleCall, mut s: RuleStatement, x: Int) raises -> Int:
    """HDBSCAN's core distances: each row's distance to its min_samples-th nearest (min_cluster_size where it is not given), itself the
    first."""
    var k = call.whole("min_samples", call.whole("min_cluster_size", 5))
    if s.p.rank(x) != 2 or call.at("metric_params") >= 0:
        return -1
    var n = s.p.dim(x, 0)
    if k < 1 or k > n:
        return -1
    var far = apart_table(s, x, x, call.text("metric", String("euclidean")), call.real("p", 2.0))
    if far < 0:
        return -1
    var made = s.p.line(_ranked(s, far, k))
    stated_checked(s, made, s.answer)
    return made
