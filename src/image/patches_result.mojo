# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE ANSWER OF A PIXEL GRAPH (lane w742, 2026-12-23): the RESULT fields of `img_to_graph` and `grid_to_graph`,
allocated once the column knows the graph's size, so the device writes straight into them. The CSR form is the four
fields every sparse answer of the library has (graph.indptr int64, graph.indices int32, graph.data float32, graph.shape;
x_neighbors/graph_fn_entry.mojo `_keep_csr`), the dense one the field `graph`. Shared by both columns
(image/patches_device.mojo, image/host/patches_host.mojo). Once per call."""
from core.device_lent import LentAnswers
from core.fn_entry_kit import FnF32Ptr, FnResult, FN_F32, FN_I32, FN_I64

comptime GRAPH_MAX_ENTRIES = 2147483647


@fieldwise_init
struct GridPlan(ImplicitlyCopyable, Movable):
    """One graph: the grid, the image's float32 words (0: every value is 1), the mask's (0: every voxel is kept) and
    the form asked for."""
    var nx: Int
    var ny: Int
    var nz: Int
    var image: Int
    var mask: Int
    var dense: Bool

    def voxels(self) -> Int:
        return self.nx * self.ny * self.nz


@fieldwise_init
struct GraphFields(ImplicitlyCopyable, Movable):
    """The allocated fields' first words (a dense graph has `data` alone)."""
    var indptr: MutPointer[Int64, MutUntrackedOrigin]
    var indices: MutPointer[Int32, MutUntrackedOrigin]
    var data: FnF32Ptr


def graph_result(dense: Bool) -> FnResult:
    """The empty RESULT of a graph in the form asked for."""
    if dense:
        var one: List[String] = [String("graph")]
        var kind: List[Int] = [FN_F32]
        return FnResult(one^, kind^)
    var names: List[String] = [String("graph.indptr"), String("graph.indices"), String("graph.data"),
                               String("graph.shape")]
    var dtypes: List[Int] = [FN_I64, FN_I32, FN_F32, FN_I64]
    return FnResult(names^, dtypes^)


def graph_alloc(mut result: FnResult, dense: Bool, side: Int, entries: Int) raises -> GraphFields:
    """`graph_alloc` of fields in host memory."""
    var none = LentAnswers(False)
    return graph_alloc(result, dense, side, entries, none)


def graph_alloc(mut result: FnResult, dense: Bool, side: Int, entries: Int, mut answers: LentAnswers) raises -> GraphFields:
    """The fields of a side x side graph of `entries` stored entries; the shape is written here. With `answers.there` the
    arrays' words are device memory, which `answers` hands to `result` after the run (core/device_lent.mojo)."""
    if dense:
        if side > 0 and side > GRAPH_MAX_ENTRIES // side:
            raise Error("ValueError: the dense graph of " + String(side) + " pixels has " + String(side) + " x "
                        + String(side) + " values; at most " + String(GRAPH_MAX_ENTRIES)
                        + " are supported (return_as='csr' stores the edges only)")
        var data = answers.alloc(result, 0, [side, side])
        return GraphFields(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=data),
                           MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=data),
                           FnF32Ptr(unsafe_from_address=data))
    var indptr = answers.alloc(result, 0, [side + 1])
    var indices = answers.alloc(result, 1, [entries])
    var data = answers.alloc(result, 2, [entries])
    var shape = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=result.alloc(3, [2]))
    shape[unsafe_offset=0] = Int64(side)
    shape[unsafe_offset=1] = Int64(side)
    return GraphFields(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=indptr),
                       MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=indices),
                       FnF32Ptr(unsafe_from_address=data))
