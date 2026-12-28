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


def ccp_collapse_links[PATH: Bool = False](left: CcpI32P, parent: CcpI32P, r_node: CcpF64P, r_branch: CcpF64P,
                                           n_leaves: CcpI64P, keep: CcpI32P, nodes: Int, alpha: Float64,
                                           path: Int = 0) -> Int:
    """Collapse the weakest links of one tree: each branch's leaf count and summed leaf cost from `r_node` (every
    node's own cost), leaves first; then, while the root is a split, the split of the smallest (R(t) - R(branch)) /
    (leaves - 1), the first in node order on a tie, becomes a leaf unless its effective alpha exceeds `alpha`, and its
    ancestors' counts and costs follow. The caller sets `parent` (-1 for the root) and `keep` (all 1); on return
    keep[i] is 1 for the nodes of the pruned tree and n_leaves[i] the leaves below a kept node. Returns the kept node
    count. Each buffer holds `nodes` words (the largest index written is nodes - 1).
    PATH (lane w707a, a compile-time variant: the pruning runs the statements it ran): the pruning path of
    `cost_complexity_pruning_path` (_tree.pyx `ccp_pruning_path` with `_PathFinder`, which never stops: the caller gives
    alpha = inf), recorded at the address `path`: step s's effective alpha at word s and the tree's summed leaf cost
    after it at word nodes + s, step 0 the grown tree at alpha 0 (2 x nodes words: at most one step a split after it).
    Returns the step count."""
    var steps = 0
    for i in range(nodes - 1, -1, -1):  # small-loop(the tree's nodes, leaves first: each branch's leaves and cost)
        var l = Int(left[unsafe_offset=i])
        if l == -1:
            r_branch[unsafe_offset=i] = r_node[unsafe_offset=i]
            n_leaves[unsafe_offset=i] = 1
        else:
            r_branch[unsafe_offset=i] = r_branch[unsafe_offset=l] + r_branch[unsafe_offset=l + 1]
            n_leaves[unsafe_offset=i] = n_leaves[unsafe_offset=l] + n_leaves[unsafe_offset=l + 1]
    comptime if PATH:
        var saved = CcpF64P(unsafe_from_address=path)
        saved[unsafe_offset=0] = 0.0
        saved[unsafe_offset=nodes] = r_branch[unsafe_offset=0]
        steps = 1
    var largest = 1.7976931348623157e308  # numpy.finfo(float64).max, scikit-learn's start
    while Int(left[unsafe_offset=0]) != -1 and keep[unsafe_offset=Int(left[unsafe_offset=0])] != 0:  # small-loop(the pruning steps: at most the tree's splits)
        var effective = largest
        var best = -1
        for i in range(nodes):  # small-loop(the tree's nodes: the weakest link among the splits still standing)
            var l = Int(left[unsafe_offset=i])
            if keep[unsafe_offset=i] == 0 or l == -1 or keep[unsafe_offset=l] == 0:
                continue
            var a = (r_node[unsafe_offset=i] - r_branch[unsafe_offset=i]) / Float64(n_leaves[unsafe_offset=i] - 1)
            if a < effective:
                effective = a
                best = i
        if best < 0 or alpha < effective:
            break
        for j in range(best + 1, nodes):  # small-loop(the tree's nodes after it: its branch leaves the tree)
            var p = Int(parent[unsafe_offset=j])
            if p == best or keep[unsafe_offset=p] == 0:
                keep[unsafe_offset=j] = 0
        var n_pruned = n_leaves[unsafe_offset=best] - 1
        n_leaves[unsafe_offset=best] = 1
        var r_diff = r_node[unsafe_offset=best] - r_branch[unsafe_offset=best]
        r_branch[unsafe_offset=best] = r_node[unsafe_offset=best]
        var anc = Int(parent[unsafe_offset=best])  # (audit w643a: its own name, not the loop's `a` above)
        while anc != -1:  # small-loop(the collapsed split's ancestors)
            n_leaves[unsafe_offset=anc] -= n_pruned
            r_branch[unsafe_offset=anc] += r_diff
            anc = Int(parent[unsafe_offset=anc])
        comptime if PATH:
            var saved = CcpF64P(unsafe_from_address=path)
            saved[unsafe_offset=steps] = effective
            saved[unsafe_offset=nodes + steps] = r_branch[unsafe_offset=0]
            steps += 1
    comptime if PATH:
        return steps
    var kept = 0
    for i in range(nodes):  # small-loop(the tree's nodes: the pruned tree's count)
        if keep[unsafe_offset=i] != 0:
            kept += 1
    return kept
