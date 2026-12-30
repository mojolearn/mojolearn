# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Host-pointer surface for the hierarchy section: single-linkage agglomerative
clustering.

**THIS IS THE ENTRY THE PYTHON PACKAGE USES.**
`bindings/_mojolearn_solver.mojo` calls `linkage_fit_host` and
`python/mojolearn/_hierarchy_impl.py` calls that, so everything below is what
a `mojolearn.AgglomerativeClustering(linkage='single').fit(X)` actually runs
(the default linkage is 'ward' since 2026-12-06: the x_cluster tree route,
`x_cluster/agglo.mojo`, not this entry). The shape is
`dbscan/estimator.mojo`'s: host pointers in, device buffers owned here for
exactly one call, results read back, nothing retained.

The spanning tree and the labels are `hierarchy/impl/linkage.mojo::single_linkage`'s
(cuML `cpp/src/hierarchy/linkage.cu`, forwarding to cuVS
`cluster/detail/single_linkage.cuh` and RAFT's Boruvka MST); the merge tree
between them is scikit-learn's (x_cluster/single_order.mojo). The lane's
README, `NOT_IMPLEMENTED.tsv` are the record of what is and is
not in it, and this file re-decides none of it.

WHICH TREE THE LINE NUMBERS BELOW COME FROM. cuML `upstream/cuml-v26.08.00`
(265b9da) and cuVS `upstream/cuvs-v26.08.00` (6ba2ce2), read 2026-08-24.
The lane elsewhere cites cuVS at `94c2819` and RAFT at `661a3b8`,
which are the UNTAGGED default-branch checkouts rather than the release
tags; the code is the same in both trees but the LINE NUMBERS are not, so a
citation here and one in the lane's own files can disagree by a few dozen
lines and both be right about the same statement.

X IS ROW-MAJOR, unlike `solver/estimator.mojo`'s. cuML's
`AgglomerativeClustering.fit` calls `check_inputs(..., order="C")`
(`agglomerative.pyx:144-152`) and `pairwise_distances` reads the dense
design row by row, so the layout the Python `_arrays.as_f32_c` already
produces is the layout this takes. No copy beyond the host-to-device one.

==========================================================================
DEVIATION 881 -- THE CONNECTIVITY DEFAULT IS THE C++ ONE, NOT THE PYTHON ONE
==========================================================================
WHAT THEIRS DOES: cuML has two defaults for the same knob. The C++ entry
defaults `use_knn = false` (`linkage.hpp:43-44`), the PAIRWISE arm; their
Python estimator defaults `connectivity="knn"` (`agglomerative.pyx:123`),
the KNN_GRAPH arm.

WHAT OURS DOES: `use_knn` defaults False here and `connectivity` defaults
`"pairwise"` at the Python surface, because the `Linkage::KNN_GRAPH`
specialization (`connectivities.cuh:49`), the cross-component fix-up it
needs (`connect_knn_graph`'s two overloads, `mst.cuh:67` and `:131`) and
`merge_msts` (`mst.cuh:32`) are rung 2 and NOT IMPLEMENTED. `use_knn=True` is
not quietly downgraded: it reaches `get_distance_graph`, which REFUSES IT
BY NAME. So the default here is cuML's C++ default and scikit-learn's dense
graph, and their Python default is the arm that raises.

Recorded as a deviation rather than left implicit because it is a DEFAULT
that differs from the reference estimator, and a caller
implementing a cuML script gets a different graph without asking for one.

THE PYTHON PATH EMITS NO IDENTITY CARD, AND THAT IS OWED
--------------------------------------------------------
`solver/estimator.mojo` hands `cd_fit_traced` a live `IdentityTrace`, so a
Python coordinate-descent fit writes the same card its Mojo driver does.
There is no equivalent here: the implemented `single_linkage` entry takes no
trace, and `hierarchy/linkage_main.mojo` builds its eight-stage card by
RE-RUNNING `pairwise_distances` and `build_sorted_mst` beside the fit. A
card written from this file would either duplicate that work on every fit
or carry a different stage list from the lane's, and a card that cannot be
diffed against `linkage.*` is worse than none. So: the certified card is
`hierarchy/linkage_main.mojo`'s, this path runs the same `single_linkage`
entry, and no claim is made here that a Python fit was carded. Closing that
gap means threading an `IdentityTrace` through `single_linkage.mojo`, which
belongs to the hierarchy lane, not to this surface.

WHAT IS REFUSED, AND WHERE
--------------------------
All of it is the implemented code's, reached from here: `use_knn=True` (rung 2,
`get_distance_graph`), every metric but L2SqrtExpanded (1) and L2Expanded
(0) (`pairwise_distances`), `n_rows < 2` and `n_rows > 46340`, `n_clusters
< 1` and `n_clusters > n_rows` (`single_linkage.cuh`), and the `children` /
`labels` size checks in `linkage.mojo` itself.

ON THE 46340 BOUND, because the lane's own justification names the wrong
arm. `hierarchy/NOT_IMPLEMENTED.tsv` and `connectivities.mojo` both say "their
`int nnz = m * m` (`connectivities.cuh:145`)". In BOTH cuVS trees that
declaration belongs to the `Linkage::KNN_GRAPH` specialization, which is
the arm that is NOT implemented; the PAIRWISE arm declares `size_t nnz = m * m`
(`connectivities.cuh:191` in the tag, `:197` at `94c2819`). The BOUND still
stands -- `m` is their `int` `value_idx`, so the product overflows before
it is widened to `size_t` -- but the citation points at the other
specialization. Reported, not edited: those two files belong to the
hierarchy lane.
"""

from std.memory import unsafe_memcpy
from max.gpu.host import DeviceContext
from core.fold_x_device import fold_x_fill, fold_x_store_into
from x_cluster.single_order import single_linkage_children

from hierarchy.impl.cluster.detail.agglomerative import extract_flattened_clusters
from hierarchy.impl.cluster.detail.connectivities import (
    DISTANCE_L2_SQRT_EXPANDED,
    LINKAGE_KNN_GRAPH,
    LINKAGE_PAIRWISE,
)
from hierarchy.impl.cluster.detail.single_linkage import build_dist_mst, single_linkage_clusters_admit
from hierarchy.impl.linkage import LINKAGE_DEFAULT_C


def linkage_fit_host(
    ctx: DeviceContext,
    x_ptr: MutPointer[Float32, MutUntrackedOrigin],
    children_ptr: MutPointer[Int32, MutUntrackedOrigin],
    labels_ptr: MutPointer[Int32, MutUntrackedOrigin],
    info_ptr: MutPointer[Int32, MutUntrackedOrigin],
    n_rows: Int,
    n_cols: Int,
    n_clusters: Int,
    metric: Int = DISTANCE_L2_SQRT_EXPANDED,
    use_knn: Bool = False,
    c: Int = LINKAGE_DEFAULT_C,
    x_word: Int = 0,
) raises -> Int:
    """Cluster host-resident ROW-MAJOR data. Returns the Boruvka round count.

    `x_word` < 0 (lane vdf-scope-cluster8, core/fold_x_device.mojo): X is a
    model-selection fold's slot of the x_prep store, copied device to device
    into the solver's X (`x_ptr` is not read); the same words as the upload.

    `x_ptr` is `n_rows x n_cols` float32, row-major.
    `children_ptr` receives `(n_rows - 1) * 2` Int32 -- the dendrogram, one
    merge per row as scikit-learn builds them from Prim's walk from row 0
    (x_cluster/single_order.mojo, the host column's body too).
    `labels_ptr` receives `n_rows` Int32 in `0..n_clusters-1`, numbered by
    cuVS's `extract_flattened_clusters` (descending root index), which is NOT
    scikit-learn's numbering; below 0 (lane w1144) it is a slot's word, and
    the labels are left there, device to device.
    `info_ptr` receives two Int32: `[0]` the Boruvka round count (the card's
    `linkage.mst.rounds`, an integer stage), `[1]`
    `n_connected_components`.

    `n_connected_components` is 1, as `single_linkage.cuh:301` returns: the PAIRWISE graph is complete
    (`build_sorted_mst` refuses a tree that does not join every row).
    """
    if n_rows < 2:
        raise Error(
            "linkage_fit_host needs n_rows >= 2, got " + String(n_rows)
        )
    if n_cols < 1:
        raise Error(
            "linkage_fit_host needs n_cols >= 1, got " + String(n_cols)
        )

    single_linkage_clusters_admit(n_clusters, n_rows)
    var merges = n_rows - 1
    var x = ctx.enqueue_create_buffer[DType.float32](n_rows * n_cols)
    var mst_rows = ctx.enqueue_create_buffer[DType.int32](merges)
    var mst_cols = ctx.enqueue_create_buffer[DType.int32](merges)
    var mst_weights = ctx.enqueue_create_buffer[DType.float32](merges)
    var children = ctx.enqueue_create_buffer[DType.int32](2 * merges)
    var labels = ctx.enqueue_create_buffer[DType.int32](n_rows)
    ctx.synchronize()

    if x_word < 0:
        fold_x_fill(ctx, x, x_word, n_rows * n_cols)
    else:
        ctx.enqueue_copy(dst_buf=x, src_ptr=x_ptr)
    ctx.synchronize()

    # the minimum spanning tree on the device; the merge tree from it is the walk of x_cluster/single_order.mojo, serial
    # by nature, over the n - 1 edges (lane w702a: was the device's dendrogram, then that walk's order over it); the
    # labels are cut from that tree on the device
    var rounds = build_dist_mst(
        ctx, x, n_rows, n_cols, c if use_knn else 0, metric, LINKAGE_KNN_GRAPH if use_knn else LINKAGE_PAIRWISE,
        mst_rows, mst_cols, mst_weights,
    )
    var edge_rows = List[Int32](length=merges, fill=0)
    var edge_cols = List[Int32](length=merges, fill=0)
    var edge_weights = List[Float32](length=merges, fill=0.0)
    ctx.enqueue_copy(dst_ptr=edge_rows.unsafe_ptr(), src_buf=mst_rows)
    ctx.enqueue_copy(dst_ptr=edge_cols.unsafe_ptr(), src_buf=mst_cols)
    ctx.enqueue_copy(dst_ptr=edge_weights.unsafe_ptr(), src_buf=mst_weights)
    ctx.synchronize()
    var pairs = single_linkage_children(edge_rows, edge_cols, edge_weights, n_rows)
    ctx.enqueue_copy(dst_buf=children, src_ptr=pairs.unsafe_ptr())
    extract_flattened_clusters(ctx, labels, children, n_clusters, n_rows)
    if Int(labels_ptr) < 0:
        fold_x_store_into(ctx, Int(labels_ptr), labels, n_rows)  # (waits)
    else:
        var hl = ctx.enqueue_create_host_buffer[DType.int32](n_rows)
        ctx.enqueue_copy(dst_ptr=hl.unsafe_ptr(), src_buf=labels)
        ctx.synchronize()
        unsafe_memcpy(dest=labels_ptr, src=hl.unsafe_ptr(), count=n_rows)
        _ = hl^

    unsafe_memcpy(dest=children_ptr, src=pairs.unsafe_ptr(), count=2 * merges)
    info_ptr.unsafe_store(0, Int32(rounds))
    info_ptr.unsafe_store(1, Int32(1))  # `SingleLinkageOutput.n_connected_components`: a complete graph has one

    # [[mojo-buffer-freed-at-last-use]]: every buffer outlives the queue.
    _ = len(pairs)
    _ = x^
    _ = mst_rows^
    _ = mst_cols^
    _ = mst_weights^
    _ = children^
    _ = labels^
    return rounds
