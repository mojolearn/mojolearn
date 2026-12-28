# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE QUESTION TO A TREE, AS A SEAM SEES IT (audit w1024a, 2026-12-28; the form of core/kept_tree.mojo): a value another
library reads, and writes its answer's words into, by its address. One type is it, cluster/tree_ask.mojo `TreeAsk`.
capi/split/front/cluster/seam_tree_asked.mojo passes one on without knowing its fields, so that split form names no module of
the cluster family (tools/ops/layering.json rule d).

A LEAF: no import, no state."""


trait AskedTree:
    def question(self) -> Int:
        """Which question it asks (cluster/tree_ask.mojo TREE_ASK_*)."""
        ...
