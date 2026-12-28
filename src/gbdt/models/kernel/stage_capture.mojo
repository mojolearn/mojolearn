# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE PREDICT'S CAPTURE (lane w520-s4a): the scikit-learn classes' staged_predict / staged_predict_proba /
staged_decision_function and apply read the cursor of the ordinary tree-by-tree predict
(gbdt/methods/doc_parallel_boosting.mojo `predict_capture`) after each tree, instead of predicting the first k trees
afresh for every k (which cost n_estimators (n_estimators + 1) / 2 tree evaluations). One pass over the trees, the
captures kept on the device and downloaded once, after the link.

The captured layout is PLANE-MAJOR over virtual rows v = row * n_stages + stage: `stage[k * (n_rows * n_stages) + v]`,
exactly the cursor's layout for n_rows * n_stages rows, so the one link kernel (gbdt/models/kernel/resident_link.mojo
`resident_link_kernel`) turns it into row-major [row][stage][width] with any link, which is the C order of the
answer's (rows, stages, width).

No arithmetic: a copy of float32 words, so the captured values are the cursor's bits (stage k of a staged capture is
the bits the whole predict of the first k trees gives: one float32 add per tree in tree order into a cursor seeded
with the bias)."""
from max.gpu import block_idx, block_dim, grid_dim, thread_idx


def stage_capture_kernel(
    cursor: MutPointer[Float32, MutAnyOrigin],
    stage: MutPointer[Float32, MutAnyOrigin],
    n_rows_in: Int32,
    dim_in: Int32,
    n_stages_in: Int32,
    first_in: Int32,
    count_in: Int32,
):
    """Stages `first` .. `first + count - 1` of every row take the cursor's current value (count above 1: the stages
    an early-stopped model repeats). One thread per row, grid-stride."""
    var n = Int(n_rows_in)
    var d = Int(dim_in)
    var s = Int(n_stages_in)
    var first = Int(first_in)
    var count = Int(count_in)
    var r = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var stride = Int(block_dim.x) * Int(grid_dim.x)
    while r < n:
        for k in range(d):
            var value = cursor[unsafe_offset=k * n + r]
            var base = k * (n * s) + r * s + first
            for j in range(count):
                stage[unsafe_offset=base + j] = value
        r += stride
