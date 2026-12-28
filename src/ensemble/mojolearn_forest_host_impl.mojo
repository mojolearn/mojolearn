# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Typed prediction and output-copy loops moved word for word from
bindings/_mojolearn_forest_host.mojo. The shell unpacks the Python arguments,
releases the GIL and calls these."""
from ensemble.forest_host_predict import (
    et_host_predict,
    et_host_trees,
    rf_host_predict,
    rf_host_trees,
)


def forest_host_vote_into(
    is_rf: Bool,
    rows: List[Float32],
    offsets_p: MutPointer[Int32, MutUntrackedOrigin],
    colid_p: MutPointer[Int32, MutUntrackedOrigin],
    quesval_p: MutPointer[Float32, MutUntrackedOrigin],
    left_p: MutPointer[Int32, MutUntrackedOrigin],
    leaves_p: MutPointer[Float32, MutUntrackedOrigin],
    op: MutPointer[Float32, MutUntrackedOrigin],
    n_rows: Int, n_cols: Int, n_trees: Int, num_outputs: Int, n_nodes: Int,
) raises:
    """The RF or ET host vote, written to the caller's `op`."""
    var out = List[Float32](length=n_rows * num_outputs, fill=Float32(0.0))
    if is_rf:
        var trees = rf_host_trees(
            offsets_p, colid_p, quesval_p, left_p, leaves_p,
            n_trees, n_nodes, n_cols, num_outputs,
        )
        rf_host_predict(trees, rows, n_rows, n_cols, n_trees, num_outputs, out)
    else:
        var trees = et_host_trees(
            offsets_p, colid_p, quesval_p, left_p, leaves_p,
            n_trees, n_nodes, n_cols, num_outputs,
        )
        et_host_predict(trees, rows, n_rows, n_cols, n_trees, num_outputs, out)
    for i in range(n_rows * num_outputs):
        op[unsafe_offset=i] = out[i]


# TOMBSTONE: forest_host_gbdt_sigmoid (dead native entry: no live caller) deleted 2026-10-26 by 65616e765; code recoverable at 485ba9cc1.
# Restore: git apply experiments/removed/forest_host_gbdt_sigmoid.patch
# (The forest host table's GBDT raw predict, CTR expansion and sigmoid pair bodies, ops 5 to 7, read by no caller
# once the GBDT member's CPU CTR route was gone, are deleted; the GBDT CPU entries keep their own.)
