# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE NEIGHBOUR TREE A STATE KEEPS, AS A SEAM SEES IT: a value another library reads by its address, and whether a tree
stands in it. One type is it, cluster/tree_state.mojo `StateTree`. capi/split/front/cluster/seam_neighbor_tree.mojo passes
one on without knowing its fields, so that split form names no module of the cluster family (tools/ops/layering.json rule
d) and an edit of the tree's fields reaches the library that owns the state and the one that builds the tree, no other.

A LEAF: no import, no state."""


trait KeptTree:
    def stands(self) -> Bool:
        """Whether a tree was built and not dropped since."""
        ...
