# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE WEAKEST-LINK LOOP of minimal cost-complexity pruning, one body (lane w707, moved whole out of
ensemble/forest_member_run.mojo `_ccp_prune_tree`, lanes w643b / w702a) for the forests' and decision trees'
`ccp_alpha` (`_ccp_prune_tree`, which makes the node costs from the exported trees' moments) and the boosting classes'
(gbdt/methods/stage_tree_body.mojo `stage_prune`, from the stage tree's gradient sums).

scikit-learn 1.9.1, sklearn/tree/_tree.pyx `_cost_complexity_prune` with `_AlphaPruner`. The tree's layout: node 0 the
root, `left[i]` node i's left child and `left[i] + 1` its right one, -1 a leaf, children after their parent. Model
structure on the host, one tree's words only; no import but the pointer types, no GPU."""

comptime CcpI32P = MutPointer[Int32, MutUntrackedOrigin]
comptime CcpI64P = MutPointer[Int64, MutUntrackedOrigin]
comptime CcpF64P = MutPointer[Float64, MutUntrackedOrigin]


def ccp_collapse_links(left: CcpI32P, parent: CcpI32P, r_node: CcpF64P, r_branch: CcpF64P, n_leaves: CcpI64P,
                       keep: CcpI32P, nodes: Int, alpha: Float64) -> Int:
    """Collapse the weakest links of one tree: each branch's leaf count and summed leaf cost from `r_node` (every
    node's own cost), leaves first; then, while the root is a split, the split of the smallest (R(t) - R(branch)) /
    (leaves - 1), the first in node order on a tie, becomes a leaf unless its effective alpha exceeds `alpha`, and its
    ancestors' counts and costs follow. The caller sets `parent` (-1 for the root) and `keep` (all 1); on return
    keep[i] is 1 for the nodes of the pruned tree and n_leaves[i] the leaves below a kept node. Returns the kept node
    count. Each buffer holds `nodes` words (the largest index written is nodes - 1)."""
    for i in range(nodes - 1, -1, -1):  # small-loop(the tree's nodes, leaves first: each branch's leaves and cost)
        var l = Int(left[i])
        if l == -1:
            r_branch[i] = r_node[i]
            n_leaves[i] = 1
        else:
            r_branch[i] = r_branch[l] + r_branch[l + 1]
            n_leaves[i] = n_leaves[l] + n_leaves[l + 1]
    var largest = 1.7976931348623157e308  # numpy.finfo(float64).max, scikit-learn's start
    while Int(left[0]) != -1 and keep[Int(left[0])] != 0:  # small-loop(the pruning steps: at most the tree's splits)
        var effective = largest
        var best = -1
        for i in range(nodes):  # small-loop(the tree's nodes: the weakest link among the splits still standing)
            var l = Int(left[i])
            if keep[i] == 0 or l == -1 or keep[l] == 0:
                continue
            var a = (r_node[i] - r_branch[i]) / Float64(n_leaves[i] - 1)
            if a < effective:
                effective = a
                best = i
        if best < 0 or alpha < effective:
            break
        for j in range(best + 1, nodes):  # small-loop(the tree's nodes after it: its branch leaves the tree)
            var p = Int(parent[j])
            if p == best or keep[p] == 0:
                keep[j] = 0
        var n_pruned = n_leaves[best] - 1
        n_leaves[best] = 1
        var r_diff = r_node[best] - r_branch[best]
        r_branch[best] = r_node[best]
        var anc = Int(parent[best])  # (audit w643a: its own name, not the loop's `a` above)
        while anc != -1:  # small-loop(the collapsed split's ancestors)
            n_leaves[anc] -= n_pruned
            r_branch[anc] += r_diff
            anc = Int(parent[anc])
    var kept = 0
    for i in range(nodes):  # small-loop(the tree's nodes: the pruned tree's count)
        if keep[i] != 0:
            kept += 1
    return kept
