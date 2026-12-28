# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""ROWS MOVED INTO A METRIC'S SPACE, ON THE COLUMN (moved out of cluster/clext_trees.mojo `_moved`, lane w997, 2026-12-28,
so that HDBSCAN's metric_params reads the one body KDTree and BallTree read without compiling their estimator:
hdbscan/hdbscan_member.mojo). A state's metric_params make a map M (neighbors/metric_space.mojo); the euclidean
distance of rows moved by it IS the metric's distance, so a search or a fit over the moved rows is the metric's. The
move is arithmetic on every row: it runs on the library's column (`DEVICE`: neighbors/metric_space_device.mojo through
the trees' context; else the host's cores).

`tree_rows_moved_at` is the body: the rows and the moved rows at address words, each a host address or, on a GPU library,
THE FOLD X WORD of a slot (core/fold_x_device.mojo), so rows moved for a device fit never visit the host (audit w997a).
`tree_rows_moved` is the lists' form.

UNSAFE OPERATIONS: the lists as addresses (the form the two moves take), as before the move of this function; none
added."""
from cluster.clext_context import NCA_DEVCTX_SLOT
from core.neural_context import process_ctx
from neighbors.metric_space import MetricSpace, metric_space_host, metric_space_overflow
from neighbors.metric_space_device import metric_space_device


def tree_rows_moved_at[DEVICE: Bool](space: MetricSpace, x: Int, dst: Int, n: Int, d: Int) raises:
    """The n x d float32 rows at `x` in the metric's space (`space` holds a map), written at `dst`; done on return."""
    var status: Int
    comptime if DEVICE:
        status = metric_space_device(process_ctx[NCA_DEVCTX_SLOT](), x, Int(space.centre.unsafe_ptr()),
                                     Int(space.words.unsafe_ptr()), dst, n, d, space.kind)
    else:
        status = metric_space_host(x, Int(space.centre.unsafe_ptr()), Int(space.words.unsafe_ptr()), dst, n, d,
                                   space.kind)
    metric_space_overflow(status)
    _ = len(space.centre) + len(space.words)  # read through their addresses


def tree_rows_moved[DEVICE: Bool](space: MetricSpace, rows: List[Float32], n: Int, d: Int) raises -> List[Float32]:
    """`rows` in the metric's space (`space` holds a map), moved on the column."""
    var dst = List[Float32](length=max(n * d, 1), fill=Float32(0.0))
    tree_rows_moved_at[DEVICE](space, Int(rows.unsafe_ptr()), Int(dst.unsafe_ptr()), n, d)
    _ = len(rows)  # read through its address
    return dst^
