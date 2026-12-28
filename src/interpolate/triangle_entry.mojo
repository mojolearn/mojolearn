# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""SURFACES THROUGH SCATTERED POINTS, THE FUNCTIONS (lane w779): linear_nd_interpolator and clough_tocher_2d_interpolator
(griddata's 'linear' and 'cubic' in two and more dimensions are the same calls), and the fits that an interpolator object
keeps: linear_nd_fit and clough_tocher_2d_fit. Each checks its request (interpolate/admit.mojo), lays out its words and
launches cells of interpolate/triangle_cells.mojo and interpolate/facet_cells.mojo on its own column
(interpolate/run.mojo).

IN THE PLANE the triangulation is made once from the product's exact Delaunay graph (neighbors/spatial_run.mojo
`planar_delaunay_run`, the neighbour family's entry of this library's column, asked once a call), over the points' places on
a grid of 2^48 steps along the longer axis; points that share a place count once, the lowest row. That entry reads the
places' float32 words, two a coordinate, from this run's own memory and writes the graph there, on this run's own device context
(core/structured_context.mojo), so on a GPU nothing of the size of the data comes back to the host between the points and
the values.

A POINT ON A SIDE of two triangles is in the one the walk meets first: it starts from a triangle that the places alone
choose and crosses a side only for a point strictly beyond it, all in integers, so every device ends in the same one. The
two agree on the value there.

IN MORE DIMENSIONS there is no triangulation to keep: each point asked for finds its own simplex
(interpolate/facet_cells.mojo). No state."""
from core.d64_words import dadd, ddiv, dmul, dsub, dv, dw
from core.device_lent import LentAnswers
from core.fn_entry_kit import FN_F64, FN_I64, FnIntPtr, FnF64Ptr, FnResult
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_USER
from decomposition.structured_run import StWords
from interpolate.admit import (
    Asked, IP_P, InterpArray, ip_field, ip_finite, ip_needed, ip_product, ip_ranges_of, ip_rows_within, ip_shape,
)
from interpolate.piece_entry import _constants
from interpolate.run import InterpRun
from interpolate.triangle_cells import SLOPE_STATE
from interpolate.words import (
    FACET_AXES, FACET_RUN, GRID_BITS, IC_BESIDE, IC_BOXES, IC_CLOUGH, IC_CLOUGH_SLOPE, IC_CORNER_SLOPE, IC_CORNERS, IC_CURVE, IC_FACE, IC_FACET, IC_FAN, IC_GRAPH,
    IC_KEPT, IC_MIX, IC_PLACE, IC_RING, IC_SAME, IC_SLOPE_MOVE, IC_SLOPE_ROW, IC_SLOPE_SUM, IC_SLOPE_TIMES, IC_SNAP,
    IC_SPREAD, IC_TAKE, IP_BLOCK, IP_RUN, InterpArgs, ip_blocks,
)
from neighbors.neighbors_native_driver import XnDriver
from neighbors.seam_entries import nbr_xn_device_entry, nbr_xn_host_entry
from neighbors.spatial_run import planar_delaunay_room, planar_delaunay_run

#: scipy's defaults of the slopes' solve
comptime SLOPE_TOL = Float64(1e-6)
comptime SLOPE_MOST = 400
#: scipy's tolerance of a point's weights in a simplex, 100 times float64's epsilon (simplex_tolerance multiplies it)
comptime _ON_SIMPLEX = Float64(2.220446049250313e-14)
#: The steps of the conjugate gradients between two looks at whether every curve has converged.
comptime _SLOPE_LOOK = 8
#: The points looked through by the first pivot of one launch of the simplex search: more points asked for take more
#: launches, so that none runs for long.
comptime _FACET_ROUND = 1 << 28
#: 2^-80: the square of the distance out of a flat below which the points lie in it (they fill a unit cube)
comptime _FLAT = Float64(8.271806125530277e-25)


def _flat(where: String, d: Int) -> Error:
    return Error("RuntimeError: " + where + ": the triangulation needs " + String(d + 1) + " points that do not lie in one "
                 + ("line" if d == 2 else "flat of fewer dimensions"))


struct _Points(Movable):
    """The data points of a request, checked: n of them, d coordinates; `box` the least coordinates, then the factors that
    make the measures (steps of the grid in the plane, parts of the unit cube in more dimensions); `unit` the measures in
    one unit of the coordinates the caller works in: the data's, or with rescale those over their ranges."""
    var address: Int
    var lent: Bool
    var n: Int
    var d: Int
    var box: List[Float64]
    var unit: List[Float64]
    var top: List[Float64]  # the greatest coordinates

    def __init__(out self, points: InterpArray, rescale: Bool, where: String) raises:
        ip_needed(points, where, String("points"))
        if len(points.dims) != 2:
            raise Error("ValueError: invalid shape for input data points")
        self.address = points.address
        self.lent = points.lent
        self.n = points.dims[0]
        self.d = points.dims[1]
        self.box = List[Float64]()
        self.unit = List[Float64]()
        self.top = List[Float64]()
        if self.d < 2:
            raise Error("ValueError: input data must be at least 2-D")
        if self.d > FACET_AXES:
            raise Error("ValueError: " + where + ": points have at most " + String(FACET_AXES) + " coordinates here, got "
                        + String(self.d))
        ip_finite(points, "ValueError: " + where + ": points must be finite")
        if self.n <= self.d:
            raise _flat(where, self.d)
        var low = List[Float64]()
        var high = List[Float64]()
        ip_ranges_of(points, self.n, self.d, low, high)
        var most = Float64(1 << GRID_BITS) if self.d == 2 else 1.0
        var widest = 0.0
        self.top = high.copy()
        for e in range(self.d):  # small-loop(the axes)
            high[e] -= low[e]
            widest = max(widest, high[e])
        self.box = low^
        if not (widest <= 1.7976931348623157e308):
            raise Error("ValueError: " + where + ": the coordinates' differences must stay below 1.8e308")
        # one factor for every axis keeps the circles circles: a power of two, so that nothing is rounded
        var factor = 1.0
        while widest * factor > most:
            factor *= 0.5
        while widest > 0.0 and widest * factor <= 0.5 * most and factor < 4.0e307:
            factor *= 2.0
        for e in range(self.d):  # small-loop(the axes)
            var scaled = rescale and high[e] > 0.0
            self.box.append(most / high[e] if scaled else factor)
            self.unit.append(most if scaled else factor)

    def reach(self, lack: Float64) -> List[Float64]:
        """`lack`, the tolerance, then the least coordinates less it and the greatest and it, in the coordinates the caller
        works in (`unit`): outside them scipy looks for no simplex, whatever the points' scale."""
        var words = List[Float64](length=1, fill=lack)
        for side in range(2):  # small-loop(the least, the greatest)
            for e in range(self.d):  # small-loop(the axes)
                var by = dmul(dw(lack), ddiv(dw(self.unit[e]), dw(self.box[self.d + e])))
                words.append(dv(dsub(dw(self.box[e]), by) if side == 0 else dadd(dw(self.top[e]), by)))
        return words^


struct _Graph[DEVICE: Bool](Movable):
    """The Delaunay graph of the points' places as a CSR over all n rows, on the call's column: n + 1 starts, then the
    `edges` neighbours, ascending in each row; a row whose place a lower one has is empty."""
    var places: StWords[DType.int32, Self.DEVICE]
    var edges: Int

    def __init__(out self, var places: StWords[DType.int32, Self.DEVICE], edges: Int):
        self.places = places^
        self.edges = edges


def _csr[DEVICE: Bool](points: _Points, where: String) raises -> _Graph[DEVICE]:
    """The graph of the points, made where the call was asked to: their float32 rows and what follows are words of the run,
    which the neighbour family's entry of the same column reads and writes in place."""
    var n = points.n
    var u_at = 2 * n + 4
    var v_at = u_at + 2 * n
    var key_at = v_at + 2 * n
    var first_at = key_at + n
    var blocks_at = first_at + n + 1
    var kept_at = blocks_at + n // IP_RUN + 1  # the rows that stand on a place of their own, and their coordinates
    var pairs_at = kept_at + n
    var starts_at = pairs_at + 2 * n  # the graph over those: int32, two a word
    var near_at = starts_at + n // 2 + 1
    var run = InterpRun[DEVICE](near_at + planar_delaunay_room(n) // 2 + 1)
    run.load(0, points.address, 2 * n, points.lent)
    run.put(2 * n, points.box.copy())
    run.run[IC_SNAP](2 * n, 12, InterpArgs(0, u_at, v_at, 2 * n, 2))
    run.run[IC_SAME](n, 4, InterpArgs(v_at, key_at, first_at, 0, 0, 0))
    run.sort_places(key_at, n)
    run.run[IC_SAME](n, 4, InterpArgs(v_at, key_at, first_at, 0, 0, 1))
    run.put(first_at + n, List[Float64](length=1, fill=0.0))
    _constants(run, first_at, blocks_at, n + 1, 1, True)  # how many stand on a place of their own before each row
    var count = Int(run.values(first_at + n, 1)[0])
    if count < 3:
        raise _flat(where, 2)
    run.run[IC_KEPT](n, 6, InterpArgs(v_at, 0, first_at, kept_at, pairs_at, n))
    run.finish()  # the graph's entry reads those words and writes the graph's where they are
    var driver: XnDriver
    comptime if DEVICE:
        driver = XnDriver(nbr_xn_device_entry())
    else:
        driver = XnDriver(nbr_xn_host_entry())
    var edges = planar_delaunay_run(driver, run.address(pairs_at), count, run.address(starts_at), run.address(near_at))
    run.room_for_places(n + 1 + edges)
    run.run[IC_GRAPH](n + 1 + edges, 2, InterpArgs(starts_at, near_at, first_at, kept_at, n))
    run.finish()
    return _Graph[DEVICE](run.give_places(), edges)


def _cut_words(edges: Int) -> Int:
    """The words `_cut` works in."""
    return 4 * edges + 1 + edges // IP_RUN + 1


def _cut[DEVICE: Bool](mut run: InterpRun[DEVICE], n: Int, edges: Int, v_at: Int, tri_at: Int, beside_at: Int, at: Int,
                       where: String) raises -> Int:
    """The triangles of the graph that mp holds, at tri_at and beside_at (room for 2 n of them); how many. v_at the places."""
    var went = at + edges
    var count = went + edges
    var left = count + edges + 1
    var blocks = left + edges
    run.run[IC_RING](n, 200, InterpArgs(v_at, at, went, 0, n))
    run.put(count + edges, List[Float64](length=1, fill=0.0))
    run.run[IC_FACE](edges, 100, InterpArgs(v_at, at, went, 0, n, count, left))
    _constants(run, count, blocks, edges + 1, 1, True)
    var total = Int(run.values(count + edges, 1)[0])
    if total == 0:
        raise _flat(where, 2)
    run.run[IC_FAN](edges, 100, InterpArgs(v_at, at, went, 0, n, count, left, tri_at, beside_at))
    run.run[IC_BESIDE](3 * total, 2, InterpArgs(0, 0, 0, 0, 0, 0, left, 0, beside_at))
    return total


def _slope_words(n: Int, curves: Int) -> Int:
    """The words `_slopes` works in."""
    return 3 * n + 10 * n * curves + (2 * ((n + IP_RUN - 1) // IP_RUN) + SLOPE_STATE) * curves + 3


def _slopes[DEVICE: Bool](mut run: InterpRun[DEVICE], points: _Points, edges: Int, curves: Int, u_at: Int, f_at: Int,
                          factor_at: Int, to_at: Int, at: Int, tol: Float64, most: Int) raises -> Bool:
    """The slopes of the surface at the n points (interpolate/triangle_cells.mojo `ic_slope_row`'s system) by conjugate
    gradients with the points' own blocks inverted, at to_at, (n, V, 2); whether every curve converged in `most` steps:
    the largest change of a slope in a step below `tol` (`ic_slope_sum`). mp the graph, u_at the measures, f_at the values.
    A block's inverse times the system has its eigenvalues between 1/2 and 3/2, so each step leaves about a
    quarter of the error, and the last change bounds what is left."""
    var n = points.n
    var x = at + 3 * n
    var step = 2 * n * curves
    var r = x + step
    var z = r + step
    var d = z + step
    var times = d + step
    var sums = times + step
    var state = sums + 2 * ((n + IP_RUN - 1) // IP_RUN) * curves
    var tol_at = state + SLOPE_STATE * curves
    var units = n * curves
    var work = 30 * (edges // n + 1)  # an edge's operations, the mean edges a point
    # the tolerance, and what makes a slope per measure one of the coordinates that it is meant in: the data's, or with
    # rescale those divided by their ranges
    var ends: List[Float64] = [tol, points.unit[0], points.unit[1]]
    run.put(tol_at, ends^)

    var moves = InterpArgs(x, r, z, d, state, 0, at, times, 0, 0, curves)
    run.run[IC_SLOPE_ROW](n, work, InterpArgs(u_at, 0, at, 0, n))
    run.run[IC_SLOPE_TIMES](units, work, InterpArgs(u_at, f_at, 0, r, n, 1, 0, 0, 0, 0, curves))
    run.run[IC_SLOPE_MOVE](units, 16, moves)
    _slope_sum(run, n, curves, r, z, x, d, sums, state, tol_at, 1)
    var done = 0
    var settled = False
    while True:  # driver-loop: over the steps, _SLOPE_LOOK between two looks
        var words = run.values(state, SLOPE_STATE * curves)
        settled = True
        for v in range(curves):  # small-loop(one word a curve)
            settled = settled and dw(words[SLOPE_STATE * v + 3]) != UInt64(0)
        if settled or done >= most:
            break
        for _ in range(min(_SLOPE_LOOK, most - done)):  # driver-loop: over the steps
            run.run[IC_SLOPE_TIMES](units, work, InterpArgs(u_at, d, 0, times, n, 0, 0, 0, 0, 0, curves))
            _slope_sum(run, n, curves, d, times, x, d, sums, state, tol_at, 2)
            moves.i5 = 1
            run.run[IC_SLOPE_MOVE](units, 16, moves)
            _slope_sum(run, n, curves, r, z, x, d, sums, state, tol_at, 3)
            moves.i5 = 2
            run.run[IC_SLOPE_MOVE](units, 8, moves)
            done += 1
    moves.i5 = 3
    moves.i8 = factor_at
    moves.i9 = to_at
    run.run[IC_SLOPE_MOVE](units, 4, moves)
    return settled


def _slope_sum[DEVICE: Bool](run: InterpRun[DEVICE], n: Int, curves: Int, one: Int, other: Int, slopes: Int, way: Int,
                             sums: Int, state: Int, tol_at: Int, which: Int) raises:
    """The product of two vectors of each curve, in blocks and then in order, and what `which` makes of it; with the first
    estimate (1) and after a step along `way` (3) the largest slope or change of the same blocks too."""
    var blocks = (n + IP_RUN - 1) // IP_RUN
    run.run[IC_SLOPE_SUM](blocks * curves, (4 if which == 2 else 12) * IP_RUN,
                          InterpArgs(one, other, sums, state, n, 0 if which == 2 else -which, tol_at, slopes, way, 0, curves))
    run.run[IC_SLOPE_SUM](curves, 2 * blocks + 8, InterpArgs(one, other, sums, state, n, which, tol_at, 0, 0, 0, curves))


def _slope_notice(mut fields: FnResult):
    fields.notice(MEMBER_NOTICE_CATEGORY_USER,
                  String("Gradient estimation did not converge, the results may be inaccurate"))


def _not_flat[DEVICE: Bool](points: _Points, where: String) raises:
    """Whether d + 1 of the points span the space: the farthest point out of the flat of those before it, d times."""
    var n = points.n
    var d = points.d
    var u_at = n * d + 2 * d
    var ways_at = u_at + n * d
    var heads_at = ways_at + d * d
    var blocks = (n + IP_RUN - 1) // IP_RUN
    var reach_at = heads_at + 2 * blocks
    var run = InterpRun[DEVICE](reach_at + d)
    run.load(0, points.address, n * d, points.lent)
    run.put(n * d, points.box.copy())
    run.run[IC_SNAP](n * d, 6, InterpArgs(0, u_at, 0, n * d, d))
    for found in range(d):  # driver-loop: over the dimensions
        run.run[IC_SPREAD](blocks, 4 * IP_RUN * d * (found + 1), InterpArgs(u_at, ways_at, heads_at, reach_at, n, d, found, 0))
        run.run[IC_SPREAD](1, blocks, InterpArgs(u_at, ways_at, heads_at, reach_at, n, d, found, 1))
    var reach = run.values(reach_at, d)
    for e in range(d):  # small-loop(the dimensions)
        if not (reach[e] > _FLAT):
            raise _flat(where, d)


def _rows_field(mut kept: LentAnswers, mut fields: FnResult, which: Int, count: Int, wide: Int) raises -> Int:
    var shape: List[Int] = [count, wide]
    return kept.alloc(fields, which, shape)


def fn_scattered_fit[DEVICE: Bool](cubic: Bool, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises -> FnResult:
    """linear_nd_fit(points, rescale), or (cubic) clough_tocher_2d_fit(points, values, tol, maxiter, rescale): what the
    interpolators below take beside the data. Arrays points, values. 0 rescale, 1 maxiter; float 0 tol."""
    var name = String("clough_tocher_2d_fit" if cubic else "linear_nd_fit")
    var where = "mojolearn.interpolate." + name
    var points = _Points(InterpArray(a, q, 0), q[unsafe_offset=IP_P] != 0, where)
    var names: List[String] = [String("simplices"), String("neighbors")]
    var dtypes: List[Int] = [FN_I64, FN_I64]
    var curves = 0
    var values = InterpArray(a, q, 1)
    if cubic:
        names.append(String("gradients"))
        dtypes.append(FN_F64)
        if points.d != 2:
            raise Error("ValueError: this mode of interpolation available only for 2-D data")
        curves = _curves_of(values, points.n, where)
    var fields = FnResult(names^, dtypes^)
    var kept = LentAnswers(points.lent or values.lent)
    if points.d > 2:
        _not_flat[DEVICE](points, where)
        _ = _rows_field(kept, fields, 0, 0, points.d + 1)
        _ = _rows_field(kept, fields, 1, 0, points.d + 1)
        return fields^
    var n = points.n
    var graph = _csr[DEVICE](points, where)
    var edges = graph.edges
    var u_at = 2 * n + 4
    var v_at = u_at + 2 * n
    var tri_at = v_at + 2 * n
    var beside_at = tri_at + 6 * n
    var f_at = beside_at + 6 * n
    var to_at = f_at + n * curves
    var work_at = to_at + 2 * n * curves
    var run = InterpRun[DEVICE](work_at + max(_cut_words(edges), _slope_words(n, curves)))
    run.load(0, points.address, 2 * n, points.lent)
    run.put(2 * n, points.box.copy())
    run.adopt_places(graph.places)
    run.run[IC_SNAP](2 * n, 12, InterpArgs(0, u_at, v_at, 2 * n, 2))
    var made = _cut(run, n, edges, v_at, tri_at, beside_at, work_at, where)
    run.take(tri_at, 3 * made, _rows_field(kept, fields, 0, made, 3), kept.there, True)
    run.take(beside_at, 3 * made, _rows_field(kept, fields, 1, made, 3), kept.there, True)
    if cubic:
        var shape = values.dims.copy()
        shape.append(2)
        var dst = kept.alloc(fields, 2, shape)
        if curves > 0:
            run.load(f_at, values.address, n * curves, values.lent)
            if not _slopes(run, points, edges, curves, u_at, f_at, 2 * n + 2, to_at, work_at, f[unsafe_offset=0], q[unsafe_offset=IP_P + 1]):
                _slope_notice(fields)
            run.take(to_at, 2 * n * curves, dst, kept.there)
    run.finish()
    kept.give(fields)
    return fields^


def _curves_of(values: InterpArray, n: Int, where: String) raises -> Int:
    ip_needed(values, where, String("values"))
    if len(values.dims) < 1 or values.dims[0] != n:
        raise Error("ValueError: different number of values and points")
    return ip_product(values.dims, 1, len(values.dims))


struct _Kept(Movable):
    """The triangulation (and the slopes) that a caller gives back, checked: how many triangles, 0 where none was given."""
    var simplices: InterpArray
    var neighbors: InterpArray
    var gradients: InterpArray
    var count: Int

    def __init__(out self):
        """None was given."""
        self.simplices = InterpArray()
        self.neighbors = InterpArray()
        self.gradients = InterpArray()
        self.count = 0

    def __init__(out self, a: FnIntPtr, q: FnIntPtr, points: _Points, curves: Int, cubic: Bool, where: String) raises:
        self.simplices = InterpArray(a, q, 3)
        self.neighbors = InterpArray(a, q, 4)
        self.gradients = InterpArray(a, q, 5)
        self.count = 0
        var given = self.simplices.given or self.neighbors.given or self.gradients.given
        if not given or points.d != 2:
            return
        if not self.simplices.given or not self.neighbors.given or (cubic and not self.gradients.given):
            raise Error("ValueError: " + where + ": simplices, neighbors" + (" and gradients" if cubic else "")
                        + " are given together, as " + ("clough_tocher_2d_fit" if cubic else "linear_nd_fit") + " answers them")
        var wide = len(self.simplices.dims) == 2 and self.simplices.dims[1] == 3 and self.simplices.dims[0] > 0
        if not wide or self.neighbors.dims != self.simplices.dims:
            raise Error("ValueError: " + where + ": simplices and neighbors must both have the shape (m, 3)")
        self.count = self.simplices.dims[0]
        if (not ip_rows_within(self.simplices, 3 * self.count, 0, points.n)
                or not ip_rows_within(self.neighbors, 3 * self.count, -1, self.count)):
            raise Error("ValueError: " + where + ": simplices must hold rows of points and neighbors rows of simplices, or -1")
        if cubic and self.gradients.count() != 2 * points.n * curves:
            raise Error("ValueError: " + where + ": gradients must have the shape of values and a last axis of 2")


def fn_scattered[DEVICE: Bool](cubic: Bool, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises -> FnResult:
    """linear_nd_interpolator, or (cubic) clough_tocher_2d_interpolator. Arrays points, values, xi, then what the fit
    answered: simplices, neighbors, gradients. 0 rescale, 1 maxiter; floats: the fill value, tol, simplex_tolerance."""
    var name = String("clough_tocher_2d_interpolator" if cubic else "linear_nd_interpolator")
    var where = "mojolearn.interpolate." + name
    var points = _Points(InterpArray(a, q, 0), q[unsafe_offset=IP_P] != 0, where)
    var values = InterpArray(a, q, 1)
    var curves = _curves_of(values, points.n, where)
    if cubic and points.d != 2:
        raise Error("ValueError: this mode of interpolation available only for 2-D data")
    var kept = _Kept(a, q, points, curves, cubic, where)
    var whole = InterpArray(a, q, 3).given  # (a fit has looked at the points already)
    var asked = Asked(a, 2)
    var way = PLACES_GRADIENT if cubic and q[unsafe_offset=IP_P + 2] != 0 else PLACES_VALUES
    return _values_at[DEVICE](points, values, curves, asked, kept, whole, cubic, f[unsafe_offset=0], f[unsafe_offset=1], q[unsafe_offset=IP_P + 1], f[unsafe_offset=2], name, way)


def fn_corners[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises -> FnResult:
    """linear_nd_weights(points, xi, rescale, simplex_tolerance, simplices, neighbors, gradient): the arrays in the places of
    linear_nd_interpolator's, no values. 0 rescale, 2 gradient; float 2 simplex_tolerance."""
    var name = String("linear_nd_weights")
    var where = "mojolearn.interpolate." + name
    var points = _Points(InterpArray(a, q, 0), q[unsafe_offset=IP_P] != 0, where)
    var kept = _Kept(a, q, points, 0, False, where)
    var whole = InterpArray(a, q, 3).given
    var asked = Asked(a, 2)
    return _values_at[DEVICE](points, InterpArray(), 0, asked, kept, whole, False, 0.0, 0.0, 0, f[unsafe_offset=2], name,
                              PLACES_CORNERS_SLOPES if q[unsafe_offset=IP_P + 2] != 0 else PLACES_CORNERS)


#: What `_values_at` answers of the places: the values, the cubic's derivatives, the corners and weights, or those with the
#: weights' derivatives
comptime PLACES_VALUES = 0
comptime PLACES_GRADIENT = 1
comptime PLACES_CORNERS = 2
comptime PLACES_CORNERS_SLOPES = 3


def _corners_answer[DEVICE: Bool](mut run: InterpRun[DEVICE], mut held: LentAnswers, mut fields: FnResult, asked: Asked,
                                  count: Int, d: Int, place_at: Int, at: Int, way: Int) raises:
    """The corners (int64) and the weights of the `count` places at place_at, and (PLACES_CORNERS_SLOPES) the weights'
    derivatives, answered; at: count (D + 1) (D + 2) words to make them in. The points, as given, at word 0. Waits."""
    var corners = d + 1
    var size = count * corners
    var shape = asked.shape.copy()
    shape.append(corners)
    var rows = held.alloc(fields, 0, shape)
    var weights = held.alloc(fields, 1, shape)
    run.run[IC_CORNERS](size, 2, InterpArgs(place_at, at, at + size, 0, corners))
    run.take(at, size, rows, held.there, True)
    run.take(at + size, size, weights, held.there)
    if way == PLACES_CORNERS_SLOPES:
        shape.append(d)
        var slopes = held.alloc(fields, 2, shape)
        run.run[IC_CORNER_SLOPE](count, 6 * d * d * d, InterpArgs(place_at, 0, at + 2 * size, 0, 0, d))
        run.take(at + 2 * size, size * d, slopes, held.there)
    run.finish()


def scattered_values[DEVICE: Bool](points: InterpArray, values: InterpArray, mut asked: Asked, cubic: Bool, fill: Float64,
                                   tol: Float64, most: Int, tolerance: Float64, rescale: Bool, name: String) raises -> FnResult:
    """The same without a fit: griddata's 'linear' and 'cubic'."""
    var where = "mojolearn.interpolate." + name
    var own = _Points(points, rescale, where)
    var curves = _curves_of(values, own.n, where)
    return _values_at[DEVICE](own, values, curves, asked, _Kept(), False, cubic, fill, tol, most, tolerance, name)


def ip_simplex_tolerance(tolerance: Float64) raises:
    if not (tolerance > 0.0):
        raise Error("ValueError: simplex_tolerance must be positive")


def _values_at[DEVICE: Bool](points: _Points, values: InterpArray, curves: Int, mut asked: Asked, kept: _Kept,
                             whole: Bool, cubic: Bool, fill: Float64, tol: Float64, most: Int, tolerance: Float64,
                             name: String, way: Int = PLACES_VALUES) raises -> FnResult:
    """tolerance: scipy's simplex_tolerance, how many times its 100 epsilon a point's weight may lie below 0 or above 1, and the
    point itself outside the points' box, there a distance in the coordinates (`_Points.reach`). way: PLACES_*;
    without values (PLACES_CORNERS on) curves is 0."""
    var where = "mojolearn.interpolate." + name
    asked.needed(where)
    var n = points.n
    var d = points.d
    ip_simplex_tolerance(tolerance)
    asked.settle(d)
    var count = asked.count
    var corners = way >= PLACES_CORNERS
    var fields = ip_field(String("y"))
    if corners:
        var names: List[String] = [String("corners"), String("weights")]
        var dtypes: List[Int] = [FN_I64, FN_F64]
        if way == PLACES_CORNERS_SLOPES:
            names.append(String("slopes"))
            dtypes.append(FN_F64)
        fields = FnResult(names^, dtypes^)
    var held = LentAnswers(points.lent or values.lent or asked.lent() or kept.simplices.lent or kept.neighbors.lent
                           or kept.gradients.lent)
    var each_value = 2 if way == PLACES_GRADIENT else 1
    var dst = 0
    if not corners:
        var extents = ip_shape(asked.shape, values.dims, 1)
        if way == PLACES_GRADIENT:
            extents.append(2)
        dst = held.alloc(fields, 0, extents)
    var size = count * (d + 1) * (d + 2) if corners else count * curves * each_value  # the answer's words
    if size == 0:
        if corners:  # (no point asked for)
            var none = asked.shape.copy()
            none.append(d + 1)
            _ = held.alloc(fields, 0, none)
            _ = held.alloc(fields, 1, none)
            if way == PLACES_CORNERS_SLOPES:
                none.append(d)
                _ = held.alloc(fields, 2, none)
        return fields^
    var wide = 3 + 2 * d  # the words of a point's place
    # the words of both forms: the points, their box, the values, the points asked for, the measures of the two, the places
    # of the points asked for in a triangulation, the fill value, the weight a point may lack and how far it may lie from
    # the points' box (`reach`), the answer
    var box_at = n * d
    var f_at = box_at + 2 * d
    var asked_at = f_at + n * curves
    var u_at = asked_at + count * d
    var asked_u = u_at + n * d
    var place_at = asked_u + count * d
    var fill_at = place_at + count * wide
    var lack_at = fill_at + 1
    var out_at = lack_at + 1 + 2 * d
    var next_at = out_at + size
    if d > 2:
        if not whole:
            _not_flat[DEVICE](points, where)
        # the points in the order of a curve that keeps neighbours together, and the box around each FACET_RUN of them, so
        # that a pivot looks into a few boxes and not at every point
        var boxes = (n + FACET_RUN - 1) // FACET_RUN
        var key_at = next_at
        var sorted_at = key_at + n
        var box_words = sorted_at + n * d
        var room_at = box_words + 2 * d * boxes
        var run = InterpRun[DEVICE](room_at + asked.room())
        _load_data(run, points, values, curves, asked, fill, f_at, asked_at, fill_at, room_at)
        run.run[IC_SNAP](n * d, 6, InterpArgs(0, u_at, 0, box_at, d))
        run.run[IC_SNAP](count * d, 6, InterpArgs(asked_at, asked_u, 0, box_at, d))
        run.run[IC_CURVE](n, 60, InterpArgs(u_at, key_at, 0, 0, 0, d))
        run.sort_places(key_at, n)
        run.run[IC_TAKE](n * d, 1, InterpArgs(u_at, sorted_at, 0, 0, n, n, 0, 0, 0, d))
        run.run[IC_BOXES](boxes, 2 * FACET_RUN * d, InterpArgs(sorted_at, box_words, 0, 0, n, d))
        run.put(lack_at, points.reach(_ON_SIMPLEX * tolerance))
        # the word of a weight's lack; scipy's own tolerance is below what the search calls a tie
        var goes_on = lack_at if tolerance > 1.0 else 0
        var each = max(_FACET_ROUND // (boxes + 8 * FACET_RUN), 1024)
        var first = 0
        while first < count:  # driver-loop: over the launches (_FACET_ROUND)
            run.run[IC_FACET](min(each, count - first), 80 * (2 * boxes + 8 * FACET_RUN) * (d + 1),
                              InterpArgs(sorted_at, asked_u + first * d, place_at + first * wide, box_words, n, d,
                                         goes_on, asked_at + first * d, lack_at + 1))
            first += each
        if corners:
            _corners_answer(run, held, fields, asked, count, d, place_at, out_at, way)
            held.give(fields)
            return fields^
        run.run[IC_MIX](count * ip_blocks(curves), 2 * (d + 1) * IP_BLOCK,
                        InterpArgs(place_at, f_at, fill_at, out_at, d + 1, 0, 0, 0, 0, 0, curves))
        run.take(out_at, size, dst, held.there)
        run.finish()
        held.give(fields)
        return fields^
    var graph = List[_Graph[DEVICE]]()
    var edges = 0
    if kept.count == 0:
        graph.append(_csr[DEVICE](points, where))
        edges = graph[0].edges
    var room = kept.count if kept.count > 0 else 2 * n
    var v_at = next_at
    var asked_v = v_at + 2 * n
    var tri_at = asked_v + 2 * count
    var beside_at = tri_at + 3 * room
    var slope_at = beside_at + 3 * room
    var work_at = slope_at + (2 * n * curves if cubic else 0)
    var work = 0
    if kept.count == 0:
        work = max(_cut_words(edges), _slope_words(n, curves) if cubic else 0)
    var run = InterpRun[DEVICE](work_at + max(work, asked.room()))
    _load_data(run, points, values, curves, asked, fill, f_at, asked_at, fill_at, work_at)
    run.run[IC_SNAP](2 * n, 12, InterpArgs(0, u_at, v_at, box_at, 2))
    run.run[IC_SNAP](2 * count, 12, InterpArgs(asked_at, asked_u, asked_v, box_at, 2))
    var made = kept.count
    if made > 0:
        run.load(tri_at, kept.simplices.address, 3 * made, kept.simplices.lent)
        run.load(beside_at, kept.neighbors.address, 3 * made, kept.neighbors.lent)
        if cubic:
            run.load(slope_at, kept.gradients.address, 2 * n * curves, kept.gradients.lent)
    else:
        run.adopt_places(graph[0].places)
        made = _cut(run, n, edges, v_at, tri_at, beside_at, work_at, where)
        if cubic and not _slopes(run, points, edges, curves, u_at, f_at, box_at + 2, slope_at, work_at, tol, most):
            _slope_notice(fields)
    var tried = 1  # the cube root of the triangles: the walk from the nearest of so many is about as long
    while tried * tried * tried < made:
        tried += 1
    run.put(lack_at, points.reach(_ON_SIMPLEX * tolerance))
    run.run[IC_PLACE](count, 60 * tried + 200, InterpArgs(u_at, v_at, tri_at, beside_at, made, asked_u, asked_v, place_at,
                                                          tried, lack_at, asked_at, lack_at + 1))
    if corners:
        _corners_answer(run, held, fields, asked, count, d, place_at, out_at, way)
        held.give(fields)
        return fields^
    if way == PLACES_GRADIENT:
        run.run[IC_CLOUGH_SLOPE](count * curves, 260, InterpArgs(place_at, 0, tri_at, beside_at, f_at, slope_at, out_at, fill_at,
                                                                 0, 0, curves))
    elif cubic:
        run.run[IC_CLOUGH](size, 200, InterpArgs(place_at, 0, tri_at, beside_at, f_at, slope_at, out_at, fill_at, 0, 0, curves))
    else:
        run.run[IC_MIX](count * ip_blocks(curves), 6 * IP_BLOCK,
                        InterpArgs(place_at, f_at, fill_at, out_at, 3, 0, 0, 0, 0, 0, curves))
    run.take(out_at, size, dst, held.there)
    run.finish()
    held.give(fields)
    return fields^


def _load_data[DEVICE: Bool](mut run: InterpRun[DEVICE], points: _Points, values: InterpArray, curves: Int,
                             asked: Asked, fill: Float64, f_at: Int, asked_at: Int, fill_at: Int, room_at: Int) raises:
    """The points, their box, the values, the points asked for (`asked.room` words to work in at room_at) and the fill
    value to their words."""
    run.load(0, points.address, points.n * points.d, points.lent)
    run.put(points.n * points.d, points.box.copy())
    run.load(f_at, values.address, points.n * curves, values.lent)
    asked.lay(run, asked_at, room_at)
    run.put(fill_at, List[Float64](length=1, fill=fill))
