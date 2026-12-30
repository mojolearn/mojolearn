# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE STATISTICS OF A LINKAGE TABLE AS THEIR OWN FORMULAS (lane w1106g, 2026-12-30; docs/plans/SCIENTIFIC_COMPOSITION.md part (d), T4;
beside the functions since lane w1110d, answered by hierarchy/rule_rows_hierarchy.mojo), over autograd/function_rule_state.mojo.

  cluster.hierarchy.cophenet, maxdists,   of a linkage table the third column alone moves (the clusters' numbers are constant): the height
  maxinconsts, maxRstat, inconsistent,    of the merge that joins a pair; the greatest, the mean and the deviation of the merges below
  to_tree, dendrogram, *_mlab_linkage,    one; or the heights themselves at their places
  optimal_leaf_ordering

A pair table holds at most 67,108,864 numbers. (The heights of the table itself: hierarchy/rules_heights.mojo.)

CARE: once per node, output and set of shapes; the loops are over a tree's doublings and levels. State: none. Unsafe memory
operations: none."""
from autograd.function_rule_kit import RuleCall, RULE_EQ, RULE_GT
from autograd.function_rule_rows import MOST_ROWS, _column, _running, _same
from autograd.function_rule_state import RuleStatement, stated_beside
from autograd.function_rule_steps import _add_at, _counting, _index, _spread
from autograd.function_rules_expr import rule_row

comptime TREES_FIRST = 21112

comptime TREE_NAMES: StaticString = """
cluster.hierarchy.cophenet,cluster.hierarchy.maxdists,cluster.hierarchy.maxinconsts,cluster.hierarchy.maxRstat,cluster.hierarchy.inconsistent
cluster.hierarchy.to_tree,cluster.hierarchy.dendrogram,cluster.hierarchy.from_mlab_linkage,cluster.hierarchy.to_mlab_linkage,cluster.hierarchy.optimal_leaf_ordering
"""

comptime _MOST_VALUES = 67108864
comptime _FAR = 1e30


def trees_find(name: String) raises -> Int:
    """The rule of function `name`, -1 for a function without one here."""
    var row = String("")
    return TREES_FIRST if rule_row(TREE_NAMES, name, row) >= 0 else -1


def trees_words(name: String) raises -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if trees_find(name) < 0:
        return String("")
    return String(". Its rule serves the distances of the linkage table (its third column)")


def _below(mut s: RuleStatement, step: Int, merges: Int, levels: Int) raises -> Int:
    """(merges, merges): 1 where merge j is merge i or at most `levels` below it (-1: any number), of the matrix `step` of children."""
    var reach = s.p.pattern(merges, RULE_EQ)
    if levels < 0:
        reach = s.p.add(reach, step)
        var covered = 1
        while covered < merges:  # small-loop(the doublings of the depth: at most 12)
            var twice = s.p.matmul(reach, reach)
            reach = s.p.compare(RULE_GT, twice, s.p.number(twice, Float32(0)))
            covered *= 2
        return s.hold(reach)
    var layer = reach
    for _ in range(min(levels, merges)):  # small-loop(the levels asked for)
        layer = s.p.matmul(layer, step)
        reach = s.p.add(reach, layer)
    return s.hold(reach)


def trees_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The function's formula for the output asked for, -1 where these arguments have none here; an argument that decides an order
    alone (optimal_leaf_ordering's distances, the table under statistics given in R) has the gradient 0."""
    var made = _statistic(call, s)
    return stated_beside(s, made) if made >= 0 else -1


def _statistic(call: RuleCall, mut s: RuleStatement) raises -> Int:
    if call.complex:
        return -1
    var name = String(call.name[byte=call.name.rfind(".") + 1:])
    var table = s.arg(String("Z"))
    if table < 0 or s.p.rank(table) != 2 or s.p.dim(table, 1) < 3:
        return -1
    var m = s.p.dim(table, 0)
    var heights = s.p.narrow(table, 1, 2, 1)  # (m, 1)
    if name == "from_mlab_linkage" or name == "optimal_leaf_ordering":
        return s.p.pad(heights, 1, 2, 1) if call.output == 0 else -1  # (the clusters and the sizes are whole numbers: constant)
    if name == "to_mlab_linkage":
        return s.p.pad(heights, 1, 2, 0) if call.output == 0 else -1
    if name == "to_tree":
        return s.p.pad(s.p.line(heights), 0, m + 1, 0) if call.output == 3 else -1
    if m > MOST_ROWS or s.p.dim(table, 1) != 4:
        return -1
    if name == "dendrogram":
        # each distance answered is 0 or one merge's height, bit for bit
        if call.output != 1 or call.out_shape.count() * m > _MOST_VALUES:
            return -1
        var known = s.p.line(s.answer)
        s.refuse(s.p.compare(RULE_EQ, s.hold(heights), s.p.full([1, 1], Float32(0))),
                 String("a merge stands at the height 0, where a link's foot cannot be told from a leaf's"))
        var is_it = s.hold(_same(s, known, heights))
        var found = s.p.sum(is_it, [1])
        s.refuse(s.formula(String("gt(f,1)*gt(y,0)"), [String("f"), String("y")], [found, _column(s, known)]),
                 String("two merges have one height, and which of them a link shows is a choice"))
        return s.p.mul(s.p.matmul(is_it, heights), s.p.compare(RULE_GT, _column(s, known), s.p.full([1, 1], Float32(0))))
    var first = s.hold(s.p.narrow(table, 1, 0, 1))
    var second = s.hold(s.p.narrow(table, 1, 1, 1))
    var numbers = s.p.reshape(_counting(s.p, m), [1, m])
    var above = s.p.add(numbers, s.p.full([1, 1], Float32(m + 1)))
    var left = s.p.compare(RULE_EQ, first, above)  # (m, m): 1 where merge i's first cluster is merge j's
    var step = s.p.add(left, s.p.compare(RULE_EQ, second, above))
    if name == "cophenet":
        var n = m + 1
        var each = s.p.reshape(_counting(s.p, n), [1, n])
        var own = s.p.add(s.p.compare(RULE_EQ, first, each), s.p.compare(RULE_EQ, second, each))
        var members = s.p.matmul(_below(s, step, m, -1), own)  # (m, n)
        var u = s.p.add(s.p.compare(RULE_EQ, first, each), s.p.matmul(left, members))
        var v = s.hold(s.p.sub(members, u))
        var half = s.p.matmul(s.p.transpose(s.hold(u)), s.p.mul(v, heights))
        var square = s.p.add(half, s.p.transpose(half))
        # the pairs i < j in condensed order
        var pairs = n * m // 2
        var row_of = _places_of_pairs(s, n, pairs)
        var made = _index(s.p, square, row_of, [pairs])
        if call.out_shape.ndim == 1:
            return made
        var y = s.arg(String("Y"))
        if y < 0 or s.p.shapes[y].count() != pairs:
            return -1
        var a = s.p.sub(made, s.mean(made, [0]))
        var b = s.p.sub(y, s.mean(y, [0]))
        var sizes = s.p.mul(s.total(s.p.mul(a, a)), s.total(s.p.mul(b, b)))
        return s.p.div(s.total(s.p.mul(a, b)), s.p.sqrt(sizes))
    if call.output != 0:
        return -1
    if name == "inconsistent":
        var depth = call.whole("d", 2)
        if depth < 1:
            return -1
        var reach = _below(s, step, m, depth - 1)
        var count = s.p.sum(reach, [1])
        var mean = s.p.div(s.p.matmul(reach, heights), count)
        var apart = s.p.sub(s.p.transpose(heights), mean)  # (m, m)
        var squares = s.p.sum(s.p.mul(reach, s.p.mul(apart, apart)), [1])
        # (equal heights: the deviation has a corner there and the coefficient a jump from 0; to float32's digits)
        s.refuse(s.formula(String("gt(c,1)*le(q,1e-12*c*m*m)"), [String("c"), String("q"), String("m")], [count, squares, mean]),
                 String("the merges below one have equal heights"))
        var spread = s.formula(String("V=q/where(gt(c,1),c-1,1); where(gt(V,0),sqrt(where(gt(V,0),V,1)),0)"), [String("q"), String("c")],
                               [squares, count])
        var share = s.formula(String("where(gt(s,0),(h-m)/where(gt(s,0),s,1),0)"), [String("h"), String("m"), String("s")],
                              [heights, mean, spread])
        return s.p.join([mean, spread, s.hold(count), share], 1)
    var values = heights
    if name == "maxinconsts" or name == "maxRstat":
        var r = s.arg(String("R"))
        if r < 0 or s.p.rank(r) != 2 or s.p.dim(r, 0) != m or s.p.dim(r, 1) != 4:
            return -1
        var which = 3 if name == "maxinconsts" else call.whole("i", 0)
        if which < 0 or which > 3:
            return -1
        values = s.p.narrow(r, 1, which, 1)
    var all = _below(s, step, m, -1)
    var wide = _spread(s.p, s.p.transpose(values), [m, m])
    return s.p.line(s.p.largest(s.p.pick(all, wide, s.p.full([1, 1], Float32(-_FAR))), [1]))


def _places_of_pairs(mut s: RuleStatement, n: Int, pairs: Int) raises -> List[Int]:
    """The row and the column of each of the n (n - 1) / 2 pairs in condensed order: row i's pairs begin at n i - i (i + 1) / 2, and a
    pair's row is how many rows begin at or before it, less one."""
    var lines = _counting(s.p, n - 1)
    var begins = s.formula(String("n*i-i*(i+1)/2"), [String("i"), String("n")], [lines, s.constant(Float64(n))])
    var ones = s.p.full([n - 1], Float32(1))
    var marks = _add_at(s.p, [pairs], [begins], [n - 1], ones)
    var row = s.hold(s.p.sub(_running(s, marks, 0, False), s.constant(1.0)))
    var past = s.p.sub(_counting(s.p, pairs), _index(s.p, begins, [row], [pairs]))
    var column = s.hold(s.p.add(s.p.add(past, row), s.constant(1.0)))
    return [row, column]
