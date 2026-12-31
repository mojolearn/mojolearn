# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE TYPED ENTRY OF THE PICTURES' COORDINATES: the table "mojolearn.plots.functions.v1", one `NativeDescriptorCall` a column
(`plots_fn_entry_v1[DEVICE]`; core/schema/functions/spatial_plots.json and inspection_grid.json describe it) over plots/layouts.mojo
and plots/grid.mojo.

THE OPERATIONS: 0 delaunay_plot_2d, 1 convex_hull_plot_2d, 2 voronoi_plot_2d, 3 decision_boundary_grid.

THE REQUEST (descriptor; every word borrowed for the call):
  addresses (PL_ADDRESSES): 0 the points or X, 1 the simplices or the ridges' points, 2 the Voronoi vertices, 3 the ridges' vertices,
    4 where each ridge's begin
  ints (PL_INTS): 0, 1 the points' rows and columns; 2, 3 those of the array at 1; 4, 5 the vertices'; 6 the count of the ridges'
    vertices; 7 that of the places; 8 furthest_site; 9 the grid's resolution; 10 X's dtype
  floats (PL_FLOATS): 0 the grid's margin
THE RESULT: fields minted here. The grid is made on the device, X read where a session has it and the points left there for the
estimator that is asked at them. The three pictures' lines are host work on every column (why, each: plots/layouts.mojo), and a GPU
library says so in a notice. Once per call; no state."""
from core.device_lent import LentAnswers, on_device_array
from core.fn_entry_kit import FN_F64, FN_I32, FnArray, FnF64Ptr, FnIntPtr, FnResult, fields_mint, fn_lent
from core.host_ran import HOST_RAN_REPORTS, host_ran_text
from core.lent_wide import LentWide
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_USER
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.result_array import ResultArray, result_notices_append, result_shaped
from core.result_words import result_bytes, result_words
from plots.grid import grid_points
from plots.layouts import Box, VoronoiLines, line_ends, triangle_edges

comptime PL_ABI = "mojolearn.plots.functions.v1"
comptime PL_OPERATION_COUNT = 4
comptime PL_OPERATIONS = "0 delaunay_plot_2d -;1 convex_hull_plot_2d -;2 voronoi_plot_2d -;3 decision_boundary_grid eps"  # (the operations as text: tools/ops/check_hand_numbers.py)
comptime PL_ADDRESSES = 5
comptime PL_INTS = 11
comptime PL_FLOATS = 1

comptime PL_DELAUNAY = 0
comptime PL_HULL = 1
comptime PL_VORONOI = 2


def _segments(name: String, values: List[Float64]) -> ResultArray:
    """Segments as (count, 2, 2)."""
    return result_shaped(name.copy(), FN_F64, [len(values) // 4, 2, 2], result_bytes(values.unsafe_ptr(), len(values)))


def _ran_on_host(mut fields: List[ResultArray], name: String, why: String):
    """The notice of a picture whose lines a GPU library laid on the CPU."""
    var texts: List[String] = [host_ran_text("spatial." + name, "the layout of the lines", why)]
    result_notices_append(fields, texts, [MEMBER_NOTICE_CATEGORY_USER])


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
    var limits = box.bounds()
    var bounds = result_shaped(String("bounds"), FN_F64, [2, 2], result_bytes(limits.unsafe_ptr(), len(limits)))
    if operation == PL_DELAUNAY:
        var edges = triangle_edges(pairs, rows, n)
        var lines = len(edges) // 2
        fields.append(_segments("segments", line_ends(points, n, Span(edges), lines, "the triangulation")))
        fields.append(result_shaped(String("edges"), FN_I32, [lines, 2], result_bytes(edges.unsafe_ptr(), 2 * lines)))
        fields.append(bounds^)
        comptime if HOST_RAN_REPORTS:
            _ran_on_host(fields, "delaunay_plot_2d", "an edge of two triangles is drawn once, so the edges are put in order and "
                         + "counted before the answer has a size")
    elif operation == PL_HULL:
        fields.append(_segments("segments", line_ends(points, n, pairs, rows, "the hull")))
        fields.append(bounds^)
        comptime if HOST_RAN_REPORTS:
            _ran_on_host(fields, "convex_hull_plot_2d", "a hull has a few sides, whose ends a plotting library reads on the host")
    else:
        var nv = q[unsafe_offset=4]
        if q[unsafe_offset=5] != 2 or q[unsafe_offset=7] != rows + 1:
            raise Error("ValueError: mojolearn.spatial.voronoi_plot_2d: the arrays are not one 2-D diagram's")
        var lines = VoronoiLines(points, n, fn_lent[DType.float64](a[unsafe_offset=2], 2 * nv), nv, pairs,
                                 fn_lent[DType.int32](a[unsafe_offset=3], q[unsafe_offset=6]),
                                 fn_lent[DType.int32](a[unsafe_offset=4], q[unsafe_offset=7]), rows, box, q[unsafe_offset=8] != 0)
        fields.append(_segments("finite_segments", lines.finite))
        fields.append(_segments("infinite_segments", lines.infinite))
        fields.append(bounds^)
        fields.append(result_words(String("finite_ridges"), lines.finite_ridges))
        fields.append(result_words(String("infinite_ridges"), lines.infinite_ridges))
        comptime if HOST_RAN_REPORTS:
            _ran_on_host(fields, "voronoi_plot_2d", "how many ridges end and how many do not, and so the answers' sizes, follows "
                         + "from the values")
    return fields^


def _grid[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, eps: Float64) raises -> Int:
    """decision_boundary_grid: numpy.meshgrid of the two sides, and its points as rows: the RESULT's handle."""
    var n = q[unsafe_offset=0]
    var m = q[unsafe_offset=9]
    if q[unsafe_offset=1] != 2:
        raise Error("ValueError: n_features must be equal to 2. Got " + String(q[unsafe_offset=1]) + " instead.")
    var x = FnArray(a[unsafe_offset=0], q[unsafe_offset=10], [n, 2])
    var x_there = on_device_array(x)
    var fields = FnResult([String("xx0"), String("xx1"), String("grid")], [FN_F64, FN_F64, FN_F64])
    var there = LentAnswers(x_there)
    var xx0 = there.alloc(fields, 0, [m, m])
    var xx1 = there.alloc(fields, 1, [m, m])
    var points = there.alloc(fields, 2, [m * m, 2])
    grid_points[DEVICE](x.address, x_there, n, eps, m, xx0, xx1, points, there.there)
    there.give(fields)
    return fields.mint()


def plots_fn_entry_v1[DEVICE: Bool](operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int, context: Int,
                                    sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.plots.functions.v1" on the column DEVICE names (module note)."""
    try:
        if na != PL_ADDRESSES or np != PL_INTS or nf != PL_FLOATS or not aa or not pp or not ff or not result:
            raise Error("RuntimeError: mojolearn plots entry: the request layout differs")
        if operation < 0 or operation >= PL_OPERATION_COUNT:
            raise Error("RuntimeError: mojolearn plots entry: unknown operation " + String(operation))
        var a = FnIntPtr(unsafe_from_address=aa)
        var q = FnIntPtr(unsafe_from_address=pp)
        var made: Int
        if operation <= PL_VORONOI:
            made = fields_mint(_picture(operation, a, q))
        else:
            var wide = LentWide(aa, na, pp, np)  # (float32 or int32 samples on the device widened there)
            wide.array(0, 10, q[unsafe_offset=0] * q[unsafe_offset=1])
            made = _grid[DEVICE](FnIntPtr(unsafe_from_address=wide.aa), FnIntPtr(unsafe_from_address=wide.pp),
                                 FnF64Ptr(unsafe_from_address=ff)[unsafe_offset=0])
            wide.keep()
        FnIntPtr(unsafe_from_address=result)[] = made
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
