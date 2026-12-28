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
`tree_rows_moved` is the lists' form; `MovedRows` owns the moved rows of one call of a state's kept tree.

UNSAFE OPERATIONS: the lists as addresses (the form the two moves take)."""
from cluster.clext_context import NCA_DEVCTX_SLOT
from core.fold_x_device import fold_x_new, fold_x_release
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


struct MovedRows[DEVICE: Bool](Movable):
    """ONE CALL'S ROWS IN THE METRIC'S SPACE, and their owner (audit w1050a): empty until `make`; on a GPU library a slot of
    the fold store, freed when the value ends, returned or raised, else a list. Whoever makes it names it again after the
    stage that reads its word returned."""
    var home: List[Float32]
    var word: Int

    def __init__(out self):
        self.home = List[Float32]()
        self.word = 0

    def make(mut self, space: MetricSpace, x: Int, n: Int, d: Int) raises -> Int:
        """The n x d rows at the word `x` moved (`tree_rows_moved_at`); the word they stand at. Once per value."""
        comptime if Self.DEVICE:
            self.word = fold_x_new(process_ctx[NCA_DEVCTX_SLOT](), n * d)
        else:
            self.home = List[Float32](length=max(n * d, 1), fill=Float32(0.0))
            self.word = Int(self.home.unsafe_ptr())
        tree_rows_moved_at[Self.DEVICE](space, x, self.word, n, d)
        return self.word

    def __deinit__(deinit self):
        comptime if Self.DEVICE:
            if self.word < 0:
                try:
                    fold_x_release(process_ctx[NCA_DEVCTX_SLOT](), self.word)
                except:
                    pass  # (the call's own answer or refusal stands; the store keeps the slot)


def tree_rows_moved[DEVICE: Bool](space: MetricSpace, rows: List[Float32], n: Int, d: Int) raises -> List[Float32]:
    """`rows` in the metric's space (`space` holds a map), moved on the column."""
    var dst = List[Float32](length=max(n * d, 1), fill=Float32(0.0))
    tree_rows_moved_at[DEVICE](space, Int(rows.unsafe_ptr()), Int(dst.unsafe_ptr()), n, d)
    _ = len(rows)  # read through its address
    return dst^
