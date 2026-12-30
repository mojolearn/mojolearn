# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The typed bodies behind `bindings/ivf_index_arrays.mojo`'s Python doors
(lane thin-trees-metrics, 2026-10-21: moved word for word out of that shell,
so a Python-free caller reaches the same source; no Python here). The
address and parameter contracts are that file's."""
from std.memory import unsafe_memcpy

from ivf.impl.neighbors.ivf_common import ivf_id_to_i32
from x_ann.switches import ANN3_HOST_PASSES


def ivf_store_search_result(
    dp: MutPointer[Float32, MutUntrackedOrigin],
    ip: MutPointer[Int32, MutUntrackedOrigin],
    cp: MutPointer[Int32, MutUntrackedOrigin],
    distances: List[Float32],
    indices: List[UInt32],
    n_candidates: List[Int32],
    m: Int,
    k: Int,
):
    """Distances, ORIGINAL row ids as int32 (below 2^31 by the row bound;
    a short-filled slot's `IVF_OUT_OF_BOUNDS_RECORD` is -1) and the
    candidate count per query."""
    for i in range(m * k):
        dp.unsafe_store(i, distances[i])
        ip.unsafe_store(i, ivf_id_to_i32(indices[i]))
    for i in range(m):
        cp.unsafe_store(i, n_candidates[i])


def ivf_store_index_arrays(
    cp: MutPointer[Float32, MutUntrackedOrigin],
    np_: MutPointer[Float32, MutUntrackedOrigin],
    op: MutPointer[Int32, MutUntrackedOrigin],
    ip: MutPointer[Int32, MutUntrackedOrigin],
    lp: MutPointer[Float32, MutUntrackedOrigin],
    n_rows: Int,
    dim: Int,
    n_lists: Int,
    centers: List[Float32],
    center_norms: List[Float32],
    offsets: List[Int32],
    list_indices: List[UInt32],
    list_data: List[Float32],
) raises:
    """`ivf_flat_build`'s five outputs from a built index."""
    for i in range(n_lists * dim):
        cp.unsafe_store(i, centers[i])
    for i in range(n_lists):
        np_.unsafe_store(i, center_norms[i])
    for i in range(n_lists + 1):
        op.unsafe_store(i, offsets[i])
    for i in range(n_rows):
        ip.unsafe_store(i, Int32(Int(list_indices[i])))
    # lane ann-apple3, behind `ANN3_HOST_PASSES`: the n_rows x dim vectors
    # in one memcpy (the same words)
    if len(list_data) != n_rows * dim:
        raise Error("ivf_flat_build: the built index holds no list data")
    comptime if ANN3_HOST_PASSES:
        unsafe_memcpy(dest=lp, src=list_data.unsafe_ptr(), count=n_rows * dim)
    else:
        for i in range(n_rows * dim):
            lp.unsafe_store(i, list_data[i])


def ivf_store_extended_arrays(
    op: MutPointer[Int32, MutUntrackedOrigin],
    ip: MutPointer[Int32, MutUntrackedOrigin],
    lp: MutPointer[Float32, MutUntrackedOrigin],
    bp: MutPointer[Int32, MutUntrackedOrigin],
    n_total: Int,
    dim: Int,
    n_lists: Int,
    offsets: List[Int32],
    list_indices: List[UInt32],
    list_data: List[Float32],
    new_labels: List[UInt32],
    n_new: Int,
):
    """`ivf_flat_extend`'s four outputs from the extended index."""
    for i in range(n_lists + 1):
        op.unsafe_store(i, offsets[i])
    for i in range(n_total):
        ip.unsafe_store(i, Int32(Int(list_indices[i])))
    for i in range(n_total * dim):
        lp.unsafe_store(i, list_data[i])
    for j in range(n_new):
        bp.unsafe_store(j, Int32(Int(new_labels[j])))
