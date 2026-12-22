# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""A MERGE TREE ON A COLUMN (moved out of hierarchy/linkage_fn.mojo by lane w702, unchanged): its children, parent
table, heights and leaf counts as slots of the column's ops, for `cluster.hierarchy`'s functions
(hierarchy/linkage_fn.mojo) and the merge loop's child order (x_cluster/agglo.mojo)."""
from x_cluster.ops import ClusterOps
from x_cluster.tree_bodies import TREE_WALK_SIZE


struct TreeSlots(Copyable, Movable):
    """The tree's slots on the column: children, parent, heights, leaf counts."""
    var children: Int
    var parent: Int
    var hgt: Int
    var sizes: Int

    def __init__(out self, children: Int, parent: Int, hgt: Int, sizes: Int):
        self.children = children
        self.parent = parent
        self.hgt = hgt
        self.sizes = sizes


def tree_slots[O: ClusterOps](mut ops: O, children: List[Int32], hgt: List[Float32], n: Int) raises -> TreeSlots:
    """Upload the tree over n leaves once and build its parent table and leaf counts on the column."""
    var m = n - 1
    var cs = ops.put_i(children)
    var ps = ops.zeros_i(n + m)
    ops.tree_parent(cs, n, m, ps)
    var hs = ops.put(hgt)
    var ss = ops.zeros_i(m)
    ops.tree_walk(TREE_WALK_SIZE, cs, ps, hs, hs, 1, 0, n, n, ss, hs)
    return TreeSlots(cs, ps, hs, ss)
