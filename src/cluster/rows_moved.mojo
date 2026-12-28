# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""ROWS MOVED INTO A METRIC'S SPACE, ON THE COLUMN (moved out of cluster/clext_trees.mojo `_moved`, statements
unchanged, lane w997, 2026-12-28, so that HDBSCAN's metric_params reads the one body KDTree and BallTree read without
compiling their estimator: hdbscan/hdbscan_member.mojo). A state's metric_params make a map M
(neighbors/metric_space.mojo); the euclidean distance of rows moved by it IS the metric's distance, so a search or a
fit over the moved rows is the metric's. The move is arithmetic on every row: it runs on the library's column
(`DEVICE`: neighbors/metric_space_device.mojo through the trees' context; else the host's cores).

UNSAFE OPERATIONS: the four lists as addresses of the host move (the form `metric_space_host` takes), as before
the move of this function; none added."""
from cluster.space_tree_device import tree_moved_device
from neighbors.metric_space import MetricSpace, metric_space_host, metric_space_overflow


def tree_rows_moved[DEVICE: Bool](space: MetricSpace, rows: List[Float32], n: Int, d: Int) raises -> List[Float32]:
    """`rows` in the metric's space (`space` holds a map), moved on the column."""
    comptime if DEVICE:
        return tree_moved_device(space, rows, n, d)
    else:
        var dst = List[Float32](length=max(n * d, 1), fill=Float32(0.0))
        var status = metric_space_host(Int(rows.unsafe_ptr()), Int(space.centre.unsafe_ptr()),
                                       Int(space.words.unsafe_ptr()), Int(dst.unsafe_ptr()), n, d, space.kind)
        metric_space_overflow(status)
        _ = len(rows) + len(space.centre) + len(space.words)  # read through their addresses
        return dst^
