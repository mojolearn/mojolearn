# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""PAGERANK'S SCORES, IN THE WEIGHTS OF THE GRAPH (lane w1249, 2026-12-31; docs/plans/SCIENTIFIC_COMPOSITION.md part (f)), answered by
neighbors/rule_rows_neighbors.mojo. The scores are the fixed point the power iteration ends at, x = a x M + (1 - a) p, M the graph's rows
over their sums, p the teleport distribution (personalization over its sum, or 1 / n): one linear system, (I - a M)' x' = (1 - a) p',
whose own derivative is the answer's.

REFUSED, in words: a node without an outgoing edge (where the weight of any of its edges leaves 0 its row jumps from the dangling
distribution to that edge); weight=None, which reads no weight; more than 511 nodes.

CARE: once per node and set of shapes; one solve over the nodes. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall, RULE_EQ
from autograd.function_rule_state import RuleStatement, stated_checked
from autograd.member_family import MEMBER_FIT_ROWS

comptime _MOST_NODES = 511


def nodes_ranked(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The scores (n) as the solution of their system, -1 where these arguments have none."""
    var a = s.arg(String(MEMBER_FIT_ROWS))
    if a < 0 or s.p.rank(a) != 2 or call.is_text("weight") or not call.truth("weight", False):
        return -1
    var n = s.p.dim(a, 0)
    if s.p.dim(a, 1) != n or n > _MOST_NODES or call.out_shape.count() != n:
        return -1
    var whole = s.p.sum(a, [1])
    s.refuse(s.p.compare(RULE_EQ, s.hold(whole), s.p.full([1, 1], Float32(0))), String("a node has no outgoing edge"))
    var alpha = call.real("alpha", 0.85)
    var at = call.at("personalization")
    var goes: Int
    if at >= 0:
        ref numbers = call.values[at].numbers
        if len(numbers) != n:
            return -1
        var parts = List[Int]()
        var total = 0.0
        for k in range(n):  # small-loop(the teleport distribution, one number a node, once per binding)
            parts.append(s.constant(numbers[k]))
            total += numbers[k]
        goes = s.p.scale(s.p.reshape(s.p.join(parts, 0) if n > 1 else parts[0], [n, 1]), Float32((1.0 - alpha) / total))
    else:
        goes = s.p.full([n, 1], Float32((1.0 - alpha) / Float64(n)))
    var system = s.p.sub(s.p.pattern(n, RULE_EQ), s.p.scale(s.p.transpose(s.p.div(a, whole)), Float32(alpha)))
    var made = s.p.line(s.call(String("linalg.solve"), [String("a"), String("b")], [system, goes], [n, 1]))
    stated_checked(s, made, s.answer)
    return made
