# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""WHETHER A GRAPH CONVOLUTION ADDS SELF LOOPS, from its `add_self_loops` and `normalize`: PyTorch Geometric's GCNConv
constructor (read in 2.8.1 for its rule). The one reading of the pair for GCNConv (sequence/nn_graph_layer_member.mojo),
`neuralops.gcn_conv` and its backward (neuralops/fn_entry.mojo) and Sequential's gcn_conv layer
(autograd/sequential_admit.mojo). A LEAF: no import, no state; read once a construction or call."""

#: `add_self_loops`'s word when it is None (False is 0, True 1).
comptime GCN_LOOPS_UNSAID = -1


def gcn_adds_loops(word: Int, normalize: Bool) raises -> Bool:
    """None adds the self loops exactly when the layer normalizes; True without normalize is refused, for the loops are
    added by the normalization."""
    if word == GCN_LOOPS_UNSAID:
        return normalize
    if word != 0 and not normalize:
        raise Error("ValueError: 'GCNConv' does not support adding self-loops to the graph when no on-the-fly "
                    + "normalization is applied")
    return word != 0
