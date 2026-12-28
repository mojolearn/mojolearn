# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""One step of the non-symmetric tree walk (`ComputeNonSymmetricDecision
TreeBinsImpl`, `add_model_value.cu:353-395`), the ONE body every column calls
(lane gbdt-cpu-rest-4-cat-ns, 2026-11-23): the device kernel
`compute_non_symmetric_decision_tree_bins_kernel`
(`gbdt/models/kernel/add_bin_values.mojo`), the host fit's training and
held-out bins (`gbdt/host/gbdt_oracle_depthwise.mojo::_ns_bins_range`) and the
host predict (`core/gbdt_host_predict.mojo::_apply_non_symmetric_block`).

GPU-FREE: integers only, no launch, no allocation, no import. The tree is the
flat pre-order `TTreeNode` array whose `left_subtree` / `right_subtree` are
LEAF counts; `bin` accumulates the leaves to the left of the row's leaf.
"""


@always_inline
def ns_node_goes_right(feature_val: UInt32, node_bin: UInt32, take_bin: Bool) -> Bool:
    """The node's predicate on the row's (shifted, masked) feature value:
    `==` for a TakeBin (one-hot) node, `>` for a TakeGreater one."""
    if take_bin:
        return feature_val == node_bin
    return feature_val > node_bin


#: (lane w1070) The node kinds the walkers' `node_one_hot` / `take` planes hold: 0 a TakeGreater node, 1 a TakeBin
#: node (as before), 2 a TakeSet node (gbdt/models/oblivious_model.mojo `BIN_SPLIT_TAKE_SET`). Only a walk compiled for
#: a model with set nodes (its `sets` compile-time parameter) reads the third: every other walk tests "not 0" as it did.
comptime NS_NODE_KIND_SET = 2
#: `SET_SPLIT_WORDS` of gbdt/models/oblivious_model.mojo, restated: this module imports nothing.
comptime NS_SET_WORDS = 8


@always_inline
def ns_set_word_index(feature_val: UInt32, set_index: Int) -> Int:
    """Where a TakeSet node's word for the row's category code is, among the set words of its tree: set `set_index`
    holds `NS_SET_WORDS` words, code `c` is bit `c & 31` of word `c >> 5` (a code is a one-byte column's value, 0..255;
    a value past 255 cannot come out of the column's mask, and is held to the last word)."""
    var word = Int(feature_val >> UInt32(5))
    if word > NS_SET_WORDS - 1:
        word = NS_SET_WORDS - 1
    return set_index * NS_SET_WORDS + word


@always_inline
def ns_set_goes_right(feature_val: UInt32, set_word: UInt32) -> Bool:
    """The TakeSet predicate, the ONE body every column calls (the device walk kernel, the host fit's bins, the host
    predict, the importances' walk, the fit's own split of a leaf's rows): a row whose category code is in the node's
    set goes LEFT, as scikit-learn's `left_cat_bitset`; `set_word` is the word `ns_set_word_index` names."""
    return ((set_word >> (feature_val & UInt32(31))) & UInt32(1)) == UInt32(0)


@always_inline
def ns_walk_step(
    goes_right: Bool,
    left_subtree: Int,
    right_subtree: Int,
    mut bin: Int,
    mut node: Int,
) -> Bool:
    """Advances (`bin`, `node`) by one node and returns `stop`:

        right: bin += left_subtree; stop = right_subtree == 1;
               else node += left_subtree
        left:  stop = left_subtree == 1; else node += 1
    """
    if goes_right:
        bin += left_subtree
        if right_subtree == 1:
            return True
        node += left_subtree
        return False
    if left_subtree == 1:
        return True
    node += 1
    return False
