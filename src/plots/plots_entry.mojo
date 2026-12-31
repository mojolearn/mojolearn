# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE TYPED ENTRY OF THE PICTURES' COORDINATES: the table "mojolearn.plots.functions.v1" (core/schema/functions/spatial_plots.json and
inspection_grid.json describe it) over plots/layouts.mojo.

THE OPERATIONS: 0 delaunay_plot_2d, 1 convex_hull_plot_2d, 2 voronoi_plot_2d, 3 decision_boundary_grid.

THE REQUEST (descriptor; every word borrowed for the call):
  addresses (PL_ADDRESSES): 0 the points or X, 1 the simplices or the ridges' points, 2 the Voronoi vertices, 3 the ridges' vertices,
    4 where each ridge's begin
  ints (PL_INTS): 0, 1 the points' rows and columns; 2, 3 those of the array at 1; 4, 5 the vertices'; 6 the count of the ridges'
    vertices; 7 that of the places; 8 furthest_site; 9 the grid's resolution
  floats (PL_FLOATS): 0 the grid's margin
THE RESULT: fields minted here. Host code on every column: the answer is for a plotting library. Once per call; no state."""
from core.d64_words import dadd, dsub, dw
from core.fn_entry_kit import FN_F64, FN_I32, FnF64Ptr, FnIntPtr, fields_mint, fn_lent
from core.host_column import host_items
from core.host_ran import HOST_RAN_REPORTS
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.result_array import ResultArray, result_ran_on_cpu, result_shaped
from core.result_words import result_bytes
from plots.layouts import Box, VoronoiLines, line_ends, spaced, triangle_edges

comptime PL_ABI = "mojolearn.plots.functions.v1"
comptime PL_OPERATION_COUNT = 4
comptime PL_OPERATIONS = "0 delaunay_plot_2d -;1 convex_hull_plot_2d -;2 voronoi_plot_2d -;3 decision_boundary_grid eps"  # (the operations as text: tools/ops/check_hand_numbers.py)
comptime PL_ADDRESSES = 5
comptime PL_INTS = 10
comptime PL_FLOATS = 1

comptime PL_DELAUNAY = 0
comptime PL_HULL = 1
comptime PL_VORONOI = 2


def _numbers(name: String, shape: List[Int], values: List[Float64]) -> ResultArray:
    return result_shaped(name.copy(), FN_F64, shape, result_bytes(values.unsafe_ptr(), len(values)))


def _segments(name: String, values: List[Float64]) -> ResultArray:
    """Segments as (count, 2, 2)."""
    return _numbers(name, [len(values) // 4, 2, 2], values)


def _picture(operation: Int, a: FnIntPtr, q: FnIntPtr) raises -> List[ResultArray]:
    """The three of scipy.spatial."""
    var what = String("Delaunay triangulation") if operation == PL_DELAUNAY else (
        String("Convex hull") if operation == PL_HULL else String("Voronoi diagram"))
    if q[unsafe_offset=1] != 2:
        raise Error("ValueError: mojolearn.spatial: " + what + " is not 2-D")
    var n = q[unsafe_offset=0]
    var points = fn_lent[DType.float64](a[unsafe_offset=0], 2 * n)
    var box = Box(points, n, "the " + what)
    var rows = q[unsafe_offset=2]
    var pairs = fn_lent[DType.int32](a[unsafe_offset=1], rows * q[unsafe_offset=3])
    var fields = List[ResultArray]()
    if operation != PL_DELAUNAY and q[unsafe_offset=3] != 2 or operation == PL_DELAUNAY and q[unsafe_offset=3] != 3:
        raise Error("ValueError: mojolearn.spatial: " + what + " is not 2-D")
    if operation == PL_DELAUNAY:
        var edges = triangle_edges(pairs, rows, n)
        var lines = len(edges) // 2
        fields.append(_segments("segments", line_ends(points, n, Span(edges), lines, "the triangulation")))
        fields.append(result_shaped(String("edges"), FN_I32, [lines, 2], result_bytes(edges.unsafe_ptr(), 2 * lines)))
    elif operation == PL_HULL:
        fields.append(_segments("segments", line_ends(points, n, pairs, rows, "the hull")))
    else:
        var nv = q[unsafe_offset=4]
        if q[unsafe_offset=5] != 2 or q[unsafe_offset=7] != rows + 1:
            raise Error("ValueError: mojolearn.spatial.voronoi_plot_2d: the arrays are not one 2-D diagram's")
        var lines = VoronoiLines(points, n, fn_lent[DType.float64](a[unsafe_offset=2], 2 * nv), nv, pairs,
                                 fn_lent[DType.int32](a[unsafe_offset=3], q[unsafe_offset=6]),
                                 fn_lent[DType.int32](a[unsafe_offset=4], q[unsafe_offset=7]), rows, box, q[unsafe_offset=8] != 0)
        fields.append(_segments("finite_segments", lines.finite))
        fields.append(_segments("infinite_segments", lines.infinite))
    fields.append(_numbers("bounds", [2, 2], box.bounds()))
    return fields^


def _grid(a: FnIntPtr, q: FnIntPtr, eps: Float64) raises -> List[ResultArray]:
    """decision_boundary_grid: numpy.meshgrid of the two sides, and its points as rows."""
    var n = q[unsafe_offset=0]
    var m = q[unsafe_offset=9]
    if q[unsafe_offset=1] != 2:
        raise Error("ValueError: n_features must be equal to 2. Got " + String(q[unsafe_offset=1]) + " instead.")
    var box = Box(fn_lent[DType.float64](a[unsafe_offset=0], 2 * n), n, "X")
    var x = spaced(dsub(box.low[0], dw(eps)), dadd(box.high[0], dw(eps)), m)
    var y = spaced(dsub(box.low[1], dw(eps)), dadd(box.high[1], dw(eps)), m)
    var xx0 = List[Float64](length=m * m, fill=0.0)
    var xx1 = List[Float64](length=m * m, fill=0.0)
    var grid = List[Float64](length=2 * m * m, fill=0.0)

    def one(i: Int) {mut xx0, mut xx1, mut grid, imm x, imm y, imm m}:
        for j in range(m):  # row i
            xx0[i * m + j] = x[j]
            xx1[i * m + j] = y[i]
            grid[2 * (i * m + j)] = x[j]
            grid[2 * (i * m + j) + 1] = y[i]

    host_items(one, m, 4 * m * m)
    var fields = List[ResultArray]()
    fields.append(_numbers("xx0", [m, m], xx0))
    fields.append(_numbers("xx1", [m, m], xx1))
    fields.append(_numbers("grid", [m * m, 2], grid))
    return fields^


def plots_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int, context: Int,
                      sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.plots.functions.v1" (module note)."""
    try:
        if na != PL_ADDRESSES or np != PL_INTS or nf != PL_FLOATS or not aa or not pp or not ff or not result:
            raise Error("RuntimeError: mojolearn plots entry: the request layout differs")
        if operation < 0 or operation >= PL_OPERATION_COUNT:
            raise Error("RuntimeError: mojolearn plots entry: unknown operation " + String(operation))
        var a = FnIntPtr(unsafe_from_address=aa)
        var q = FnIntPtr(unsafe_from_address=pp)
        var fields: List[ResultArray]
        if operation <= PL_VORONOI:
            fields = _picture(operation, a, q)
        else:
            fields = _grid(a, q, FnF64Ptr(unsafe_from_address=ff)[unsafe_offset=0])
        comptime if HOST_RAN_REPORTS:
            result_ran_on_cpu(fields, "the coordinates are for a plotting library, made on the host")
        FnIntPtr(unsafe_from_address=result)[] = fields_mint(fields^)
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
