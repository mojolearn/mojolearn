# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SPARSE GRID OF propagate(method='pce', grid='smolyak') (lane w1419), a leaf of the call's entry (differentiate/propagate_entry.mojo) and of
its rule (differentiate/rules_propagate.mojo), which has to know how many points the call answered: Smolyak's grid of Gauss' rules of 1 to
order + 1 nodes for a standard normal variable, the same rules for every input, joined by the polynomial chaos family's own leaf
(pce/smolyak.mojo). Host, once a call or once a binding of the rule. No state."""
from core.d64_words import D64_ONE, D64_ZERO
from core.special_orth_d64 import sx_nodes_hermite
from pce.smolyak import Grid, Rule, smolyak_joined, smolyak_places


def pg_sparse_grid(n: Int, order: Int, where: String) raises -> Grid:
    """The grid of n inputs at `order` (at least 1): its points' numbers, variable after variable, and their weights, which add to 1 and of which
    some are below 0. The middle node of a rule of an odd count is 0 itself, so that the rules' centres meet."""
    var own = List[Rule]()
    for level in range(order + 1):  # small-loop(the levels)
        var count = level + 1
        var x = List[UInt64](capacity=count)
        var w = List[UInt64](capacity=count)
        for i in range(count):  # small-loop(the nodes of one rule)
            var node = sx_nodes_hermite(count, i, D64_ONE, D64_ONE)
            x.append(D64_ZERO if count % 2 == 1 and i == level // 2 else node[0])
            w.append(node[1])
        own.append(Rule(x^, w^, True))
    var kept = List[UInt64]()
    var stands = smolyak_places(own, kept)
    var rules = List[List[Rule]]()
    var distinct = List[List[UInt64]]()
    var places = List[List[List[Int]]]()
    for _ in range(n):  # small-loop(the uncertain inputs: one law for all)
        rules.append(own.copy())
        distinct.append(kept.copy())
        places.append(stands.copy())
    return smolyak_joined(rules, distinct, places, List[Int](length=n, fill=order), order, where)
