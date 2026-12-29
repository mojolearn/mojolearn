# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DERIVATIVE RULES OF THE MAPS (lane w919, 2026-12-25; docs/plans/SCIENTIFIC_COMPOSITION.md part (d), T4; task R5 of
the composition programme): interpolation, the window filters and geometric maps of ndimage, the integrals of samples, the
rotations and frames of astro, utils.extmath, special.voigt_profile. Written with autograd/function_rule_kit.mojo.

HOW A RULE USES THE LIBRARY. Most of these maps are linear in one argument, y = L v. The gradient of v is L^T G, and L is
never written here: it is asked of the function itself.
  A FILTER        L = C E, E the extension past the ends and C the filter over zeros. C^T is the same filter with every axis
                  read backwards, over G with zeros around it; E^T adds what lies outside back to the elements it was read
                  from (`_fold`; ndimage.map_coordinates of order 0 over 0, 1, 2, .. says which those are: `_read_from`).
  A LOCAL SUM     an answer that reads q neighbouring values (a piece, k + 1 B-splines, the corners of a cell): the
                  function's value for values that are 1 in every q-th place is the one weight of that place (`_tiles`,
                  `_Picked`), the function of 0, 1, 2, .. says which value is the first (`_interval`), and the session's
                  scatter adds the products up (`_add_at`). Answers times q numbers: what the forward reads, never a table
                  of answers times values.
  A FIT           c = A^-1 y, A the collocation matrix, banded: y's gradient is A^-T g by linalg.solve_banded of the band
                  turned (`_fit_back`); least squares: W^2 A (A^T W^2 A)^-1 g by linalg.solveh_banded; the smoothing spline
                  is its own adjoint between two scalings by the weights.
  A TRANSPOSED EVALUATION   a global polynomial, a rational function, radial functions: every answer reads every value.
                  The library answers L^T g itself (lane w1026, `_transposed`: interpolate.barycentric_interpolate_backward,
                  rbf_interpolator_backward), in the memory of the answer and the values.
  THE COLUMNS     what it has no transposed evaluation for (a derivative of the polynomial, nodes given several times,
                  a grid's table of axes): the function of the identity matrix is L (`_column_terms`): answers times
                  values numbers.
  A SIMPLEX       scattered points in two to ten dimensions: the corners of each place's simplex and their weights are the
                  library's own answer (interpolate.linear_nd_weights), with the weights' derivatives for the places.
  A SPLINE'S PREFILTER   its matrix is symmetric for the half-sample and periodic boundaries, and D A = A^T D with D =
                  diag(1/2, 1, .., 1, 1/2) for the whole-sample one, so the prefilter is its own adjoint between two scalings.
  A GEOMETRIC MAP the prefilter, then a local sum of (order + 1) taps an axis (`_taps`).
The derivative in the place of evaluation is the function's own next derivative (nu + 1, der + 1). A rotation's gradients
are rotations and quaternion products. Elsewhere the derivative is an expression, read and differentiated by
autograd/function_rules_expr.mojo (`_formula`).

WHERE IT RUNS. Every number a rule computes is computed on the session's device; a function node that reads an argument on
the host (knots, breakpoints, a triangulation) does so for its own call, as the forward's does. Places inside a line are
whole numbers kept as float values (`_index`, `_add_at`), exact up to 2^24 (`_MOST_PLACES`; a longer line has no rule). No
family's body is compiled here: the library is reached through function nodes alone.

WHERE NO DERIVATIVE EXISTS. A place at a breakpoint has the slope of the piece the function takes it in (the one to its
right; at the last, to its left): a one-sided derivative. The guard refuses in words, before a gradient is written: an
answer that is not finite (a place outside with extrapolate=False), a distance of 0, a rotation in gimbal lock, a point on
the Earth's axis, a gradient magnitude, norm or deviation of 0, sample points that coincide (in x).

WIDTHS. The session's: float32 between the nodes. The nodes compute in the functions' own widths.

NO RULE, in words (`fn_maps_words`): minimum, maximum, rank, median and grey filters (the answer does not say which element it
took, and where two are equal there is no derivative); fits whose knots, smoothing or iterations the data choose; monotone and
Akima fits in the values (their slopes switch with the data); the values of a Clough-Tocher surface (its slopes at the
points are found step by step, to a tolerance; its places and a radial surface's are served by the functions' own
derivatives, gradient=True, lane w1026); what a table in the words names.

CARE: once per node, output and set of shapes; the loops are over axes, arguments, taps past the ends. Nothing runs per call
or per element. State: none. Unsafe memory operations: none."""
from core.member_schema_types import (
    SchemaValue, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NONE,
    SCHEMA_VALUE_NUMBERS, SCHEMA_VALUE_ARRAY,
)
from core.json_schema_value import json_number_value
from core.native_json_value import (
    JsonDoc, JSON_ARRAY, JSON_NUMBER, json_count, json_item, json_kind, json_member, json_parse, json_write,
)
from autograd.rankn import ShapeN, rn_broadcast
from autograd.row_adjoint import OPS_ROW_ADJOINT, ROW_ADJOINT_SOFTMAX
from autograd.function_rule_kit import (
    RuleProgram, RuleCall, RuleBuild, rule_mark, RULE_EQ, RULE_GT, RULE_LT, RULE_GE, RULE_LE,
)
from autograd.function_rules_sphere import fn_arc_rule, fn_harmonic_rule  # lane w1097
from autograd.function_rules_expr import RuleGraph, rule_build, rule_diff, rule_cut, ROW_LINE_MOST

#: the rules' numbers in the table of autograd/function_rules.mojo: 8968 .. 8989 (all are taken)
comptime FN_RULE_MAPS_FIRST = 8968
comptime _ARC = 8968        # spatial.geometric_slerp (autograd/function_rules_sphere.mojo, lane w1097)
comptime _HARMONIC = 8969   # special.sph_harm_y (the same)
comptime _INTEGRAL = 8970   # integrate.trapezoid and its kin
comptime _EXTMATH = 8971    # utils.extmath
comptime _VOIGT = 8972
comptime _ATTITUDE = 8973   # astro: quaternions, matrices, Euler angles
comptime _FRAME = 8974      # astro: frames, geodesy, elements
comptime _FILTER = 8975     # ndimage: linear window filters
comptime _MAGNITUDE = 8976  # ndimage: gradient magnitudes
comptime _PREFILTER = 8977  # ndimage.spline_filter, spline_filter1d
comptime _MOVE = 8978       # ndimage: zoom, shift, rotate, affine_transform, map_coordinates
comptime _FOURIER = 8979    # ndimage.fourier_*
comptime _MEASURE = 8980    # ndimage: sum_labels, mean, variance, standard_deviation, center_of_mass
comptime _EVALUATE = 8981   # interpolate: evaluation in the place and in the values
comptime _COLUMNS = 8982    # interpolate: linear in one argument, by the function's columns
comptime _SURFACE = 8983    # interpolate: bisplev, bivariate_ and sphere_bivariate_spline_evaluate, bivariate_spline_integral
comptime _TENSOR = 8984     # interpolate: interpn, ndbspline, ndppoly
comptime _SCATTERED = 8985  # interpolate: griddata, linear_nd_interpolator, nearest_nd_interpolator
comptime _PIECES = 8986     # interpolate: the calculus of piecewise polynomials
comptime _SPLINES = 8987    # interpolate: the calculus of splines and the fits
comptime _POLYNOMIAL = 8988  # interpolate: lagrange, pade
comptime _ZETAC = 8989

# session operation codes the kit has no method for (autograd/ops_api.mojo OPS_*, nn_scatter.mojo, session_ops_extra.mojo;
# not imported: ops_api imports the rules)
comptime _OP_ARGMAX = 72
comptime _OP_TAKE = 41
comptime _OP_FLOOR = 58
comptime _OP_SIN = 61
comptime _OP_COS = 62
comptime _OP_MINIMUM = 66
comptime _OP_MAXIMUM = 67
comptime _OP_CUMSUM = 75
comptime _OP_INDEX = 76
comptime _OP_SEGMENT_SUM = 114
comptime _OP_SCATTER_ND = 117
comptime _OP_TOPK = 181

#: float32 holds every whole number up to here: the longest line whose places a rule counts
comptime _MOST_PLACES = 16777216
#: how far ndimage extends a line before the prefilter of 'nearest' and 'grid-constant' (scipy's number, and this library's:
#: image/resample_body.mojo IMG_NPAD). A compile-time number, no state
comptime _SPLINE_PAD = 12
# the expression graph's nodes that are no session operation (autograd/function_rules_expr.mojo _G_*)
comptime _NODE_INPUT = -1
comptime _NODE_NUMBER = -2
comptime _NODE_CALL = -3
comptime _NODE_PART = -4
comptime _NODE_NAMED = -5
comptime _NODE_MUL = 4
comptime _NODE_WHERE = 68
comptime _NODE_COMPARE = 69

comptime _DEG = Float32(0.017453292519943295)
comptime _RAD = Float32(57.29577951308232)

#: a line a function linear in one argument, by its columns: name | argument | how many of its axes the map mixes (0: the
#: axis `axis` names; -1: one an array of `points`; -2, -3: one, two an axis of the grid) | which output | 1: the answer
#: has the points in the axis' place, 0: they come first | the axis when it is not given | arguments a column leaves out
comptime _COLUMN_ROWS = """barycentric_interpolate|yi|0|0|1|0|
krogh_interpolate|yi|0|0|1|0|
floater_hormann_interpolate|values|0|0|1|0|
cubic_spline|y|0|0|0|0|bc_start,bc_end
rbf_interpolator|d|1|0|0|0|
griddata|values|1|0|0|0|fill_value
linear_nd_interpolator|values|1|0|0|0|fill_value
interpn|values|-1|0|0|0|fill_value
ndbspline|c|-2|0|0|0|
ndppoly|c|-3|0|0|0|
insert|c|1|1|0|0|
"""
# (cubic_spline: through two or three points alone. griddata: the values of 'cubic' in the plane. linear_nd_interpolator and
# griddata's 'linear': above ten dimensions alone, which the function does not serve (lane w1026: in two to ten the simplex
# and its weights are the library's own answer, `_scattered`). barycentric_interpolate, krogh_interpolate,
# floater_hormann_interpolate and rbf_interpolator: a derivative of the polynomial, nodes given several times or as a
# tensor, rbf's own derivatives (lane w1026: every other call is the library's transposed evaluation, `_transposed`).
# interpn, ndbspline, ndppoly: places given as several arrays, axes given as one table. insert: a periodic spline)


# ================================================================================================ the table
def _column_row(name: String) raises -> List[String]:
    """The line of `_COLUMN_ROWS` for 'interpolate.<name>', empty for none. Once per lookup."""
    var lines = rule_cut(String(_COLUMN_ROWS), ord("\n"))
    for k in range(len(lines)):  # small-loop(the table's lines)
        if name.startswith("interpolate.") and lines[k].byte_length() > 0:
            var columns = rule_cut(lines[k], ord("|"))
            if name == String("interpolate.") + columns[0]:
                return columns^
    return List[String]()


def fn_maps_find(name: String) raises -> Int:
    """The rule of the map `name`, -1 for none. Once per function node per session."""
    if name == "special.voigt_profile":
        return _VOIGT
    if name == "special.zetac":
        return _ZETAC
    if name == "special.sph_harm_y":
        return _HARMONIC
    if name == "spatial.geometric_slerp":
        return _ARC
    if name.startswith("integrate."):
        if (name == "integrate.trapezoid" or name == "integrate.cumulative_trapezoid" or name == "integrate.simpson"
                or name == "integrate.cumulative_simpson" or name == "integrate.romb"):
            return _INTEGRAL
        return -1
    if name.startswith("utils.extmath."):
        if (name == "utils.extmath.softmax" or name == "utils.extmath.squared_norm" or name == "utils.extmath.row_norms"
                or name == "utils.extmath.safe_sparse_dot" or name == "utils.extmath.fast_logdet"
                or name == "utils.extmath.make_nonnegative" or name == "utils.extmath.cartesian"
                or name == "utils.extmath.svd_flip"):
            return _EXTMATH
        return -1
    if name.startswith("astro."):
        if name.startswith("astro.quaternion_") or name == "astro.matrix_to_quaternion" or name == "astro.euler_to_quaternion":
            return _ATTITUDE
        if (name == "astro.geodetic2ecef" or name == "astro.ecef2geodetic" or name == "astro.ecef2enu"
                or name == "astro.ecef2ned" or name == "astro.geodetic2enu" or name == "astro.geodetic2ned"
                or name == "astro.enu2ecef" or name == "astro.ned2ecef" or name == "astro.enu2geodetic"
                or name == "astro.ned2geodetic" or name == "astro.eci_to_ecef" or name == "astro.ecef_to_eci"
                or name == "astro.earth_rotation_angle" or name == "astro.haversine_distance"
                or name == "astro.vincenty_inverse" or name == "astro.kepler_to_state"):
            return _FRAME
        return -1
    if name.startswith("ndimage."):
        if (name == "ndimage.correlate1d" or name == "ndimage.convolve1d" or name == "ndimage.correlate"
                or name == "ndimage.convolve" or name == "ndimage.gaussian_filter1d" or name == "ndimage.gaussian_filter"
                or name == "ndimage.uniform_filter1d" or name == "ndimage.uniform_filter" or name == "ndimage.prewitt"
                or name == "ndimage.sobel" or name == "ndimage.laplace" or name == "ndimage.gaussian_laplace"):
            return _FILTER
        if name == "ndimage.gaussian_gradient_magnitude" or name == "ndimage.generic_gradient_magnitude":
            return _MAGNITUDE
        if name == "ndimage.spline_filter" or name == "ndimage.spline_filter1d":
            return _PREFILTER
        if (name == "ndimage.zoom" or name == "ndimage.shift" or name == "ndimage.rotate"
                or name == "ndimage.affine_transform" or name == "ndimage.map_coordinates"):
            return _MOVE
        if name.startswith("ndimage.fourier_"):
            return _FOURIER
        if (name == "ndimage.sum_labels" or name == "ndimage.mean" or name == "ndimage.variance"
                or name == "ndimage.standard_deviation" or name == "ndimage.center_of_mass"):
            return _MEASURE
        return -1
    if not name.startswith("interpolate."):
        return -1
    if (name == "interpolate.bisplev" or name.endswith("bivariate_spline_evaluate")
            or name == "interpolate.bivariate_spline_integral"):
        return _SURFACE
    if (name == "interpolate.ppoly" or name == "interpolate.bpoly" or name == "interpolate.bspline"
            or name == "interpolate.splev" or name == "interpolate.spalde" or name == "interpolate.interp"
            or name == "interpolate.interp1d_values" or name == "interpolate.pchip_interpolate"
            or name == "interpolate.barycentric_interpolate" or name == "interpolate.krogh_interpolate"
            or name == "interpolate.floater_hormann_interpolate"):
        return _EVALUATE
    if name == "interpolate.interpn" or name == "interpolate.ndbspline" or name == "interpolate.ndppoly":
        return _TENSOR
    if (name == "interpolate.griddata" or name == "interpolate.linear_nd_interpolator"
            or name == "interpolate.nearest_nd_interpolator" or name == "interpolate.clough_tocher_2d_interpolator"):
        return _SCATTERED
    if name == "interpolate.lagrange" or name == "interpolate.pade":
        return _POLYNOMIAL
    if (name == "interpolate.ppoly_derivative" or name == "interpolate.ppoly_antiderivative"
            or name == "interpolate.ppoly_integrate" or name == "interpolate.bpoly_derivative"
            or name == "interpolate.bpoly_antiderivative" or name == "interpolate.bpoly_integrate"
            or name == "interpolate.ppoly_from_bernstein_basis" or name == "interpolate.bpoly_from_power_basis"
            or name == "interpolate.ppoly_from_spline" or name == "interpolate.cubic_hermite_spline"):
        return _PIECES
    if (name == "interpolate.splint" or name == "interpolate.splder" or name == "interpolate.splantider"
            or name == "interpolate.insert" or name == "interpolate.cubic_spline"
            or name == "interpolate.make_interp_spline" or name == "interpolate.make_lsq_spline"
            or name == "interpolate.make_smoothing_spline"):
        return _SPLINES
    return _COLUMNS if len(_column_row(name)) > 0 else -1


def fn_maps_words(name: String) raises -> String:
    """What the rule of the map `name` serves, or why it has none, for a refusal; empty: nothing to add. Error path only."""
    if name == "special.voigt_profile":
        return String(". Its rule serves x, sigma and gamma")
    if name == "special.sph_harm_y":
        return String(". Its rule serves the first output, in theta and phi")
    if name == "special.sph_harm_y_all":
        return String(". special.sph_harm_y has a rule: ask it for the degrees and orders, which broadcast")
    if name == "spatial.geometric_slerp":
        return String(". Its rule serves start, end and t")
    if name == "spatial.SphericalVoronoi":
        return String(". Its regions are lists of vertices that jump as the points move")
    if name.startswith("integrate."):
        if name == "integrate.romb":
            return String(". Its rule serves y")
        if fn_maps_find(name) >= 0:
            return String(". Its rule serves y and x")
        return String("")
    if name.startswith("utils.extmath."):
        if fn_maps_find(name) >= 0:
            return String(". Its rule serves dense real arrays (safe_sparse_dot: vectors and matrices)")
        return String("")
    if name.startswith("astro."):
        if name == "astro.vincenty_inverse":
            return String(". Its rule serves the distance, in the two points: the azimuths turn with the geodesic's reduced "
                          "length, which no function of the library answers")
        if name == "astro.vincenty_direct":
            return String(". Its end point moves with the geodesic's reduced length, which no function of the library answers")
        if name == "astro.state_to_kepler":
            return String(". The elements have no derivative on circular and equatorial orbits, and no rule elsewhere; "
                          "astro.kepler_to_state has one")
        if name == "astro.kepler_propagate" or name == "astro.propagate_orbits" or name == "astro.ballistic_trajectory":
            return String(". The state's transition matrix is no function of the library; integrate.solve_ivp over a saved "
                          "program has a rule")
        return String("")
    if name.startswith("ndimage."):
        if (name.find("minimum") >= 0 or name.find("maximum") >= 0 or name.find("extrema") >= 0 or name.find("grey") >= 0
                or name.find("morphological") >= 0 or name.find("tophat") >= 0 or name.find("rank") >= 0
                or name.find("median") >= 0 or name.find("percentile") >= 0):
            if name.endswith("_position"):
                return String(". Its answer is where an element stands: a whole number, which has no derivative")
            return String("")  # (lane w1106: these have a rule, and its words, in autograd/function_rules_windows.mojo)
        if name == "ndimage.map_coordinates":
            return String(". Its rule serves a real input and coordinates")
        if name == "ndimage.affine_transform":
            return String(". Its rule serves a real input and matrix; the offset and the output's shape are numbers")
        if fn_maps_find(name) == _MEASURE:
            return String(". Its rule serves input, not the labels")
        if name.startswith("ndimage.corr") or name.startswith("ndimage.conv"):
            return String(". Its rule serves real input and weights (weights without axes)")
        if fn_maps_find(name) >= 0:
            return String(". Its rule serves a real input, with one boundary mode (gaussian_filter and uniform_filter: one an "
                          "axis)")
        return String("")
    if not name.startswith("interpolate."):
        return String("")
    if (name == "interpolate.pchip_interpolator" or name == "interpolate.splrep" or name == "interpolate.make_splrep"
            or name.endswith("univariate_spline_fit") or name == "interpolate.rect_bivariate_spline_fit"
            or name == "interpolate.aaa_evaluate" or name == "interpolate.spline_knots"):
        return String("")  # (lane w1106: these have a rule, and its words, in autograd/function_rules_curves.mojo)
    if (name == "interpolate.ppoly" or name == "interpolate.bpoly" or name == "interpolate.bspline"):
        return String(". Its rule serves the coefficients c and the places of evaluation, not the breakpoints")
    if name == "interpolate.splev" or name == "interpolate.spalde":
        return String(". Its rule serves c and x, not the knots")
    if name == "interpolate.interpn":
        return String(". Its rule serves values and xi, not the grid's points, and method 'pchip' in xi on one axis alone: its "
                      "slopes switch with the values")
    if name == "interpolate.rbf_interpolator":
        return String(". Its rule serves the data d and the points x asked for, not the data points y; of the derivatives "
                      "(gradient=True) it serves a d of one axis alone")
    if name == "interpolate.griddata":
        return String(". Its rule serves values and xi, not the points (method 'cubic' in the plane: xi as one array)")
    if name == "interpolate.linear_nd_interpolator":
        return String(". Its rule serves values and xi, not the points")
    if name == "interpolate.clough_tocher_2d_interpolator":
        return String(". Its rule serves xi, one array, of the values (not of their derivatives); the surface's slopes at the "
                      "points are found step by step, to a tolerance, so it has no rule in the values")
    if name == "interpolate.nearest_nd_interpolator":
        return String(". Its rule serves y and xi (its answer does not move with xi), not the points x")
    if name == "interpolate.floater_hormann_interpolate":
        return String(". Its rule serves values and x, not the points")
    if name == "interpolate.lagrange":
        return String(". Its rule serves x and w")
    if name == "interpolate.pade":
        return String(". Its rule serves an")
    if name == "interpolate.interp":
        return String(". Its rule serves x, xp and fp without a period")
    if name == "interpolate.interp1d_values":
        return String(". Its rule serves y and xnew, not the places x of the data")
    if name == "interpolate.barycentric_interpolate" or name == "interpolate.krogh_interpolate":
        return String(". Its rule serves yi and x, not the places xi of the data")
    if name == "interpolate.ndbspline" or name == "interpolate.ndppoly":
        return String(". Its rule serves c, and the places of evaluation without nu")
    if name.find("pchip") >= 0 or name.find("akima") >= 0:
        return String(". The fit's slopes switch with the data, so it has no rule in the values; pchip_interpolate has one in x")
    if fn_maps_find(name) == _SURFACE:
        return String(". Its rule serves c and the places of evaluation, not the knots or the area's ends")
    if fn_maps_find(name) == _PIECES or name == "interpolate.splder" or name == "interpolate.splantider":
        return (String(". Its rule serves y and dydx, not the places x") if name == "interpolate.cubic_hermite_spline"
                else String(". Its rule serves the coefficients c, not the breakpoints or knots"))
    if name == "interpolate.splint" or name == "interpolate.insert":
        return String(". Its rule serves the coefficients c, not the knots")
    if fn_maps_find(name) == _SPLINES:
        return String(". Its rule serves y, where the answer is linear in it: no periodic ends, no given end derivatives, no "
                      "lam=None")
    if (name.find("splrep") >= 0 or name.find("splprep") >= 0 or name.endswith("_spline_fit") or name.find("aaa") >= 0
            or name.find("knots") >= 0 or name.find("clough_tocher") >= 0):
        return String(". The data choose its knots, its terms or its smoothing step by step; make_interp_spline and "
                      "make_lsq_spline have a rule")
    return String("")


def fn_maps_rule(rule: Int, call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """The programs of `rule` for this node into `r`; False: no rule for these arguments (module note)."""
    # an argument that no call of the function can be given again (a table, an object), or one the answer is written into
    # (but what fills a part of the answer: no rule hands it on, and NaN is the usual one)
    for k in range(len(call.values)):  # small-loop(the node's named values)
        var fine = True
        _ = _value_text(call.values[k], fine)
        if not fine and not (call.keys[k].startswith("fill_value") or call.keys[k] == "left" or call.keys[k] == "right"):
            return False
    if call.array("output") >= 0 or call.array("out") >= 0:
        return False
    if rule == _INTEGRAL:
        return _integral(call, r)
    if rule == _EXTMATH:
        return _extmath(call, r)
    if rule == _VOIGT:
        return _voigt(call, r)
    if rule == _ATTITUDE:
        return _attitude(call, r)
    if rule == _FRAME:
        return _frame(call, r)
    if rule == _FOURIER:
        return _fourier(call, r)
    if rule == _HARMONIC:
        return fn_harmonic_rule(call, r)
    if rule == _ARC:
        return fn_arc_rule(call, r)
    if call.complex:
        return False
    if rule == _ZETAC:
        return _zetac(call, r)
    if rule == _FILTER:
        return _filter(call, r)
    if rule == _MAGNITUDE:
        return _magnitude(call, r)
    if rule == _PREFILTER:
        return _prefilter(call, r)
    if rule == _MOVE:
        return _move(call, r)
    if rule == _MEASURE:
        return _measure(call, r)
    if rule == _SURFACE:
        return _surface(call, r)
    if rule == _EVALUATE:
        return _evaluate(call, r)
    if rule == _TENSOR:
        return _tensor(call, r)
    if rule == _SCATTERED:
        return _scattered(call, r)
    if rule == _POLYNOMIAL:
        return _polynomial(call, r)
    if rule == _PIECES:
        return _pieces(call, r)
    if rule == _SPLINES:
        return _splines(call, r)
    return _columns(call, r)


# ================================================================================================ calls again
def _value_text(v: SchemaValue, mut fine: Bool) -> String:
    """A named value of the node as JSON; `fine` False for one that has no such form here."""
    if v.kind == SCHEMA_VALUE_NONE:
        return String("null")
    if v.kind == SCHEMA_VALUE_BOOL:
        return String("true") if v.integer != 0 else String("false")
    if v.kind == SCHEMA_VALUE_INT:
        return String(v.integer)
    if v.kind == SCHEMA_VALUE_FLOAT:
        if v.number - v.number != 0.0:  # (an infinity or a NaN is no JSON number)
            fine = False
        return String(v.number)
    if v.kind == SCHEMA_VALUE_TEXT:
        if len(v.texts) == 0:
            return String("\"") + v.text + "\""
        var words = String("[")
        for k in range(len(v.texts)):  # small-loop(a list of names: one an axis)
            words += (String(", \"") if k > 0 else String("\"")) + v.texts[k] + "\""
        return words + "]"
    if (v.kind == SCHEMA_VALUE_NUMBERS or v.kind == SCHEMA_VALUE_ARRAY) and v.cols == 0 and v.lent_count == 0:
        var items = String("[")
        for k in range(len(v.numbers)):  # small-loop(a list argument: axes, sizes, orders, labels)
            if k > 0:
                items += ", "
            if len(v.exact) == len(v.numbers):
                items += String(v.exact[k])
            else:
                if v.numbers[k] - v.numbers[k] != 0.0:
                    fine = False
                items += String(v.numbers[k])
        return items + "]"
    fine = False
    return String("")


def _settings(call: RuleCall, without: List[String]) -> String:
    """The node's named values but the device (the kit's `tail` has it) and those of `without`, as JSON members that each
    begin with a comma."""
    var text = String("")
    for k in range(len(call.keys)):  # small-loop(the node's named values)
        var kept = call.keys[k] != "device"
        for j in range(len(without)):  # small-loop(a few names)
            if call.keys[k] == without[j]:
                kept = False
        if kept:
            var fine = True
            text += String(", \"") + call.keys[k] + "\": " + _value_text(call.values[k], fine)
    return text^


def _whole_given(call: RuleCall, name: String) raises -> String:
    """Array argument `name` as the node's arguments write its numbers ({"@array": [1, 1]}), "" for a tensor's. The degrees k
    and the orders nu of a tensor grid are whole numbers, which the function takes as nothing else, and the numbers of a
    call reach a rule as float tensors (autograd/function_args.mojo `rule_numbers`): the rule's own call of
    interpolate.ndbspline was refused "k of dtype code 0 is not accepted" (lane w937). Once per such argument per binding."""
    var doc = JsonDoc()
    var raw = List[UInt8](capacity=call.arguments.byte_length())
    raw.extend(call.arguments.as_bytes())
    var root = json_parse(doc, raw)
    var at = json_member(doc, root, name)
    if json_member(doc, at, "@array") < 0:
        return String("")
    var bytes = List[UInt8]()
    json_write(doc, at, bytes)
    return String(from_utf8=Span(bytes))


def _again(mut p: RuleProgram, call: RuleCall, name: String, arrays: List[Int], settings: String,
           dims: List[Int]) raises -> Int:
    """Function `name` on the node's array arguments, argument j being value arrays[j] (below 0: left out)."""
    var members = String("")
    var args = List[Int]()
    var whole = name == "interpolate.ndbspline" or name == "interpolate.ndppoly"
    for j in range(len(call.array_keys)):  # small-loop(the node's array arguments)
        if arrays[j] < 0:
            continue
        if whole and (call.array_keys[j] == "k" or call.array_keys[j] == "nu"):
            var given = _whole_given(call, call.array_keys[j])
            if given.byte_length() > 0:
                members += (String(", ") if members.byte_length() > 0 else String("")) + "\"" + call.array_keys[j] + "\": "
                members += given
                continue
        # (the items of an array list stand one behind another under one key)
        var first = True
        var last = True
        for i in range(len(call.array_keys)):  # small-loop(as above)
            if call.array_keys[i] == call.array_keys[j] and arrays[i] >= 0:
                if i < j:
                    first = False
                if i > j:
                    last = False
        if first:
            if members.byte_length() > 0:
                members += ", "
            members += String("\"") + call.array_keys[j] + "\": "
            if not last:
                members += "["
        else:
            members += ", "
        members += String("{\"@input\": ") + String(len(args)) + "}"
        if last and not first:
            members += "]"
        args.append(arrays[j])
    return p.call(name, args, members + settings, dims)


def _keep_others(mut r: RuleBuild, call: RuleCall, but: Int) -> List[Int]:
    """Every array argument but number `but` kept for the backward: its value there, by argument (-1 for `but`)."""
    var kept = List[Int]()
    for j in range(len(call.array_keys)):  # small-loop(the node's array arguments)
        kept.append(-1 if j == but else r.keep_input(call.array_inputs[j]))
    return kept^


def _entry(call: RuleCall, name: String) -> Int:
    """The place of array argument `name` among the node's, -1 when it was not given."""
    for j in range(len(call.array_keys)):  # small-loop(the node's array arguments)
        if call.array_keys[j] == name:
            return j
    return -1


def _wants_only(call: RuleCall, r: RuleBuild, served: List[String]) -> Bool:
    """Every array argument that needs a gradient is one of `served`."""
    for j in range(len(call.array_keys)):  # small-loop(the node's array arguments)
        if not r.wants(call.array_inputs[j]):
            continue
        var found = False
        for k in range(len(served)):  # small-loop(a few names)
            if call.array_keys[j] == served[k]:
                found = True
        if not found:
            return False
    return True


# ================================================================================================ expressions
def _formula(mut p: RuleProgram, text: String, names: List[String], values: List[Int],
             by: List[String]) raises -> List[Int]:
    """The values of the expressions `text` holds (autograd/function_rules_expr.mojo THE EXPRESSIONS) over the named values
    of `p`; with `by`, for each expression its derivative in each value `by` names."""
    var g = RuleGraph()
    var ids = List[Int]()
    for k in range(len(names)):  # small-loop(the expression's names)
        ids.append(g.input(k))
    var wanted = rule_build(g, text, names, ids)
    if len(by) > 0:
        var slopes = List[Int]()
        for j in range(len(wanted)):  # small-loop(the expressions)
            for b in range(len(by)):  # small-loop(the variables)
                for k in range(len(names)):  # small-loop(as above)
                    if names[k] == by[b]:
                        slopes.append(rule_diff(g, wanted[j], ids[k]))
        wanted = slopes^
    return rule_lowered(p, g, wanted, values)


def rule_lowered(mut p: RuleProgram, g: RuleGraph, wanted: List[Int], values: List[Int]) raises -> List[Int]:
    """The nodes `wanted` of a graph whose input k is value values[k] of `p`, as values of `p` (lane w1106: `_formula`'s own
    loop, the same statements, for a rule that differentiates its graph twice)."""
    # only the nodes an answer reads
    var count = len(g.nodes)
    var used = List[Bool](length=count, fill=False)
    for j in range(len(wanted)):  # small-loop(the answers)
        used[wanted[j]] = True
    for back in range(count):  # small-loop(one rule's nodes, the last first)
        var k = count - 1 - back
        if not used[k]:
            continue
        if g.nodes[k].op == _NODE_NAMED:
            if g.nodes[k].ints[0] < 0:
                raise Error("RuntimeError: mojolearn: internal error in a derivative rule: the value of " + g.nodes[k].text)
            used[g.nodes[k].ints[0]] = True
            continue
        for j in range(len(g.nodes[k].args)):  # small-loop(one node's operands)
            if j == 0 and g.nodes[k].op == _NODE_MUL and g.nodes[g.nodes[k].args[0]].op == _NODE_NUMBER:
                continue
            used[g.nodes[k].args[j]] = True
    var at = List[Int](length=count, fill=-1)
    for k in range(count):  # small-loop(one rule's nodes, each after its operands)
        if not used[k]:
            continue
        var node = g.nodes[k].copy()
        if node.op == _NODE_INPUT:
            at[k] = values[node.ints[0]]
        elif node.op == _NODE_NUMBER:
            at[k] = p.full([1], Float32(node.value))
        elif node.op == _NODE_NAMED:
            at[k] = at[node.ints[0]]
        elif node.op == _NODE_MUL and g.nodes[node.args[0]].op == _NODE_NUMBER:
            at[k] = p.scale(at[node.args[1]], Float32(g.nodes[node.args[0]].value))
        elif node.op == _NODE_WHERE:
            at[k] = p.pick(at[node.args[0]], at[node.args[1]], at[node.args[2]])
        elif node.op == _NODE_COMPARE:
            at[k] = p.compare(node.ints[0], at[node.args[0]], at[node.args[1]])
        elif node.op == _NODE_CALL:
            var members = String("")
            var args = List[Int]()
            var shape = p.shapes[at[node.args[0]]]
            for j in range(len(node.args)):  # small-loop(one call's arrays)
                members += String(", \"" if j > 0 else "\"") + node.keys[j] + "\": {\"@input\": " + String(j) + "}"
                args.append(at[node.args[j]])
                shape = rn_broadcast(shape, p.shapes[at[node.args[j]]])
            at[k] = p.call(node.text, args, members + node.extra, shape.dims())
        elif node.op == _NODE_PART:
            var shape = p.dims(at[node.args[0]])
            at[k] = p.output(at[node.args[0]], node.ints[0], shape)
        elif len(node.args) == 2:
            at[k] = p._binary(node.op, at[node.args[0]], at[node.args[1]])
        else:
            at[k] = p._unary(node.op, at[node.args[0]])
    var answers = List[Int]()
    for j in range(len(wanted)):  # small-loop(the answers)
        answers.append(at[wanted[j]])
    return answers^


def _give_formula(call: RuleCall, mut r: RuleBuild, text: String, names: List[String], values: List[Int],
                  scales: Float32) raises:
    """The gradient of each array argument named in `names` that needs one, items of one number each: the derivative of the
    one expression `text`, which holds the incoming gradient, times `scales` for an angle (`_is_angle`)."""
    var by = List[String]()
    var to = List[Int]()
    for k in range(len(names)):  # small-loop(the expression's names)
        var i = call.array(names[k])
        if r.wants(i):
            by.append(names[k].copy())
            to.append(i)
    if len(by) == 0:
        return
    var made = _formula(r.backward, text, names, values, by)
    for k in range(len(by)):  # small-loop(the served arguments)
        _give_items(call, r, to[k], r.backward.scale(made[k], scales) if _is_angle(by[k]) else made[k])


def _items_of(call: RuleCall) -> Int:
    """How many items a call of astro has: the most any argument of one number an item has."""
    var most = 1
    for j in range(len(call.array_keys)):  # small-loop(the node's array arguments)
        most = max(most, call.in_shapes[call.array_inputs[j]].count())
    return most


def _give_items(call: RuleCall, mut r: RuleBuild, i: Int, v: Int) raises:
    """`give` of one number an item (or one for all of them) to input i, whose items are its elements in their order."""
    if not r.wants(i):
        return
    _items_sum(r, i, _spread(r.backward, v, [_items_of(call), 1]), 1)


def _is_angle(name: String) -> Bool:
    """An argument of astro that is an angle in the call's unit."""
    return (name.startswith("lat") or name.startswith("lon") or name == "inc" or name == "raan" or name == "argp"
            or name == "nu")


# ================================================================================================ layout
def _spread(mut p: RuleProgram, v: Int, dims: List[Int]) raises -> Int:
    """v repeated to the extents `dims`."""
    var none = p.full(dims, Float32(0))
    var shape = p.dims(v)
    var same = len(shape) == len(dims)
    if same:
        for k in range(len(dims)):  # small-loop(the axes)
            same = same and shape[k] == dims[k]
    return v if same else p.add(v, none)


def _count(dims: List[Int], start: Int, end: Int) -> Int:
    var n = 1
    for k in range(start, end):  # small-loop(the axes)
        n *= dims[k]
    return n


def _to_last(mut p: RuleProgram, v: Int, axis: Int) raises -> Int:
    var order = List[Int]()
    for k in range(p.rank(v)):  # small-loop(the axes)
        if k != axis:
            order.append(k)
    order.append(axis)
    return p.permute(v, order)


def _from_last(mut p: RuleProgram, v: Int, axis: Int) raises -> Int:
    var order = List[Int]()
    var last = p.rank(v) - 1
    for k in range(last):  # small-loop(the axes)
        if k == axis:
            order.append(last)
        order.append(k)
    if axis == last:
        order.append(last)
    return p.permute(v, order)


def _points_first(mut p: RuleProgram, v: Int, at: Int, points: Int) raises -> Int:
    """v, whose axes at .. at + points - 1 are the points', as (points, the rest): two axes."""
    var order = List[Int]()
    for k in range(points):  # small-loop(the axes)
        order.append(at + k)
    for k in range(p.rank(v)):  # small-loop(the axes)
        if k < at or k >= at + points:
            order.append(k)
    var moved = p.permute(v, order)
    var dims = p.dims(moved)
    return p.reshape(moved, [_count(dims, 0, points), _count(dims, points, len(dims))])


def _eye(mut p: RuleProgram, n: Int) raises -> Int:
    return p.pattern(n, RULE_EQ)


def _counting(mut p: RuleProgram, n: Int) raises -> Int:
    """0, 1, .., n - 1."""
    var ones = p.full([n], Float32(1))
    var shape = p.shapes[ones]
    return p.node(_OP_CUMSUM, [ones], [0, 1, 0], List[Float32](), shape)


def _take(mut p: RuleProgram, v: Int, ids: Int, n: Int) raises -> Int:
    """The rows of v that the n whole numbers `ids` name."""
    var dims = p.dims(v)
    dims[0] = n
    return p.node(_OP_TAKE, [v, ids], [0], List[Float32](), ShapeN.of(dims))


def _scatter(mut p: RuleProgram, rows: Int, ids: Int, n: Int) raises -> Int:
    """(n, width): row s is the sum of the rows whose number is s."""
    return p.node(_OP_SEGMENT_SUM, [rows, ids], [n], List[Float32](), ShapeN.of([n, p.dim(rows, 1)]))


def _axis_front(mut p: RuleProgram, v: Int, axis: Int) raises -> Int:
    """v as (its extent along `axis`, the rest): two axes."""
    return _points_first(p, v, axis, 1)


def _axis_home(mut p: RuleProgram, v: Int, dims: List[Int], axis: Int) raises -> Int:
    """The other way: v, (dims[axis], the rest), as an array of extents `dims`."""
    var front: List[Int] = [dims[axis]]
    var order = List[Int]()
    for d in range(len(dims)):  # small-loop(the axes)
        if d != axis:
            front.append(dims[d])
        order.append(0 if d == axis else (d + 1 if d < axis else d))
    return p.permute(p.reshape(v, front), order)


def _index(mut p: RuleProgram, v: Int, places: List[Int], shape: List[Int]) raises -> Int:
    """v read at whole-number places (float values), one array of them for each of its first axes, which broadcast to
    `shape`: `shape` and v's other axes."""
    var args: List[Int] = [v]
    var axes = List[Int]()
    for k in range(len(places)):  # small-loop(the indexed axes)
        args.append(places[k])
        axes.append(k)
    var dims = shape.copy()
    for d in range(len(places), p.rank(v)):  # small-loop(the axes)
        dims.append(p.dim(v, d))
    return p.node(_OP_INDEX, args, axes, List[Float32](), ShapeN.of(dims))


def _add_at(mut p: RuleProgram, dims: List[Int], places: List[Int], shape: List[Int], rows: Int) raises -> Int:
    """The adjoint of `_index`: zeros of extents `dims` with every row of `rows`, (`shape`, the other extents), added at its
    place. One order of the additions on every column (autograd/nn_scatter.mojo nn_scatter_nd)."""
    var columns = List[Int]()
    var last = shape.copy()
    last.append(1)
    for k in range(len(places)):  # small-loop(the indexed axes)
        columns.append(p.reshape(_spread(p, places[k], shape), last))
    var at = p.join(columns, -1)
    var zeros = p.full(dims, Float32(0))
    return p.node(_OP_SCATTER_ND, [zeros, at, rows], [1], List[Float32](), ShapeN.of(dims))


def _tiles(mut p: RuleProgram, n: Int, q: Int) raises -> Int:
    """(n, q): row i has its 1 in column i mod q."""
    var times = (n + q - 1) // q
    var block = p.reshape(_eye(p, q), [1, q, q])
    var many = _spread(p, block, [times, q, q])
    return p.narrow(p.reshape(many, [times * q, q]), 0, 0, n)


struct _Picked(Movable):
    """Answers that read q neighbouring ones of n values, the first at `first`: the places (m, q) and, `pick`, (m, q, q),
    which column of a table over `_tiles` holds each of them. An answer may read past the values' ends (`loose`): `held`
    is then 0 there, and the place a value's own."""
    var m: Int
    var n: Int
    var q: Int
    var at: Int
    var pick: Int

    def __init__(out self, mut p: RuleProgram, first: Int, m: Int, n: Int, q: Int, loose: Bool) raises:
        self.m = m
        self.n = n
        self.q = q
        self.at = p.add(p.reshape(first, [m, 1]), p.reshape(_counting(p, q), [1, q]))
        var held = -1
        if loose:
            held = p.mul(p.compare(RULE_GE, self.at, p.number(self.at, Float32(0))),
                         p.compare(RULE_LT, self.at, p.number(self.at, Float32(n))))
            self.at = p.mul(self.at, held)
        self.pick = _index(p, _tiles(p, n, q), [self.at], [m, q])
        if loose:
            self.pick = p.mul(self.pick, p.reshape(held, [m, q, 1]))

    def back(self, mut p: RuleProgram, table: Int, g: Int) raises -> Int:
        """(n, curves): the gradient of the values, `table` (m, per, q) the answers for `_tiles`, g (m, per, curves)."""
        var curves = p.dim(g, 2)
        var rows = p.matmul(self.pick, p.matmul(p.transpose(table), g))
        return _add_at(p, [self.n, curves], [self.at], [self.m, self.q], p.reshape(rows, [self.m, self.q, curves]))

    def weights(self, mut p: RuleProgram, table: Int) raises -> Int:
        """(m, q): the weight of each value read, `table` (m, q) the answers for `_tiles`."""
        return p.reshape(p.matmul(self.pick, p.reshape(table, [self.m, self.q, 1])), [self.m, self.q])


# ================================================================================================ integrals
def _integral(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """Integrals of samples (signal/integ_body.mojo THE TERMS). Each term of a line is an expression of two or three samples
    and the widths of their intervals; the gradient of a sample is the sum of its terms' derivatives. A cumulative answer's
    incoming gradient reaches term t from every later answer: the running sum from the end."""
    var iy = call.array("y")
    var ix = call.array("x")
    if iy < 0 or call.complex:
        return False
    var rank = call.in_shapes[iy].ndim
    var axis = call.whole("axis", -1)
    if axis < 0:
        axis += rank
    if rank < 1 or axis < 0 or axis >= rank:
        return False
    var n = call.in_shapes[iy].d[axis]
    if n < 2:
        return False
    var romb = call.name == "integrate.romb"
    var cumulative = call.name.startswith("integrate.cumulative")
    var parabola = call.name.endswith("simpson") and (n > 2 or not cumulative)
    var in_x = r.wants(ix)
    var y = r.keep_input(iy) if in_x else -1
    var x = r.keep_input(ix) if ix >= 0 else -1
    var g = r.gradient()
    if in_x:
        # two samples at one point: the terms' quotients jump there
        var points = r.guard.values(ix, call.in_ids[ix])
        var ax = axis if call.in_shapes[ix].ndim == rank else r.guard.rank(points) - (rank - axis)
        if call.in_shapes[ix].ndim == 1:
            ax = 0
        if ax >= 0 and r.guard.dim(points, ax) == n and parabola:
            var later = r.guard.narrow(points, ax, 1, n - 1)
            var earlier = r.guard.narrow(points, ax, 0, n - 1)
            var same = r.guard.compare(RULE_EQ, later, earlier)
            r.refuse_if(same, String("two sample points are equal, where Simpson's weights have no derivative in x"))
    # the incoming gradient of every term, the axis last and `lines` in front
    var dims = call.in_shapes[iy].dims()
    var terms = n - 1
    var lined = List[Int]()
    for k in range(rank):  # small-loop(the axes)
        if k != axis:
            lined.append(dims[k])
    if cumulative:
        g = _to_last(r.backward, g, axis)
        if r.backward.dim(g, -1) == n:  # (`initial`: the first answer is a constant)
            g = r.backward.narrow(g, -1, 1, n - 1)
        var shape = r.backward.shapes[g]
        g = r.backward.node(_OP_CUMSUM, [g], [rank - 1, 0, 1], List[Float32](), shape)
    else:
        lined.append(1)
        g = r.backward.reshape(g, lined)
        _ = lined.pop()
    if romb:
        # the weights by level (signal/integ_body.mojo): the function of the samples that are 1 on one level and 0 on the
        # others, over how many they are
        var levels = 0
        while (1 << levels) < n - 1:  # small-loop(the levels)
            levels += 1
        var places = _counting(r.backward, n)
        var weights = r.backward.full([n], Float32(0))
        for l in range(levels + 1):  # small-loop(the levels: at most log2 of the samples)
            # the multiples of the level's step that the level above has not (a power of 2 divides exactly)
            var multiples = List[Int]()
            for up in range(2 if l > 0 else 1):  # small-loop(this level and the one above)
                var over = r.backward.scale(places, Float32(1) / Float32((n - 1) >> (l - up)))
                var whole = r.backward._unary(_OP_FLOOR, over)
                multiples.append(r.backward.compare(RULE_EQ, over, whole))
            var level = multiples[0] if l == 0 else r.backward.sub(multiples[0], multiples[1])
            var held = Float32(2) if l == 0 else Float32(1 << (l - 1))
            var text = _settings(call, [String("axis")])
            var sum = r.backward.call(call.name, [level], String("\"y\": {\"@input\": 0}") + text, List[Int]())
            var each = r.backward.scale(sum, Float32(1) / held)
            var part = r.backward.mul(level, each)
            weights = r.backward.add(weights, part)
        var dy = r.backward.mul(g, weights)
        r.give(iy, _from_last(r.backward, dy, axis))
        return True
    lined.append(terms)
    if not cumulative:
        g = _spread(r.backward, g, lined)
    # the widths of the intervals, along the last axis
    var h: Int
    var along = 0
    if x >= 0:
        x = r.backward.values(x, call.in_ids[ix])
        if call.in_shapes[ix].ndim > 1:
            if call.in_shapes[ix].ndim < rank:  # (numpy's broadcast: the missing axes in front)
                var filled = List[Int](length=rank - call.in_shapes[ix].ndim, fill=1)
                var given = r.backward.dims(x)
                for k in range(len(given)):  # small-loop(the axes)
                    filled.append(given[k])
                x = r.backward.reshape(x, filled)
            x = _to_last(r.backward, x, axis)
            along = 1
        if r.backward.dim(x, -1) != n:  # (one point for every sample: widths of 0)
            var wide = r.backward.dims(x)
            wide[len(wide) - 1] = n
            x = _spread(r.backward, x, wide)
        var later = r.backward.narrow(x, -1, 1, n - 1)
        var earlier = r.backward.narrow(x, -1, 0, n - 1)
        h = r.backward.sub(later, earlier)
    else:
        h = r.backward.full([n - 1], Float32(call.real("dx", 1.0)))
    if y >= 0:
        y = _to_last(r.backward, r.backward.values(y, call.in_ids[iy]), axis)
    var dy = List[Int]()  # terms of the gradient of y, each of n samples
    var dh = List[Int]()  # and of the widths, each of n - 1
    if not parabola:
        var half = r.backward.scale(g, Float32(0.5))
        var each = r.backward.mul(half, h)
        dy.append(r.backward.pad(each, -1, 0, 1))
        dy.append(r.backward.pad(each, -1, 1, 0))
        if in_x:
            var pair = r.backward.add(r.backward.narrow(y, -1, 1, n - 1), r.backward.narrow(y, -1, 0, n - 1))
            dh.append(r.backward.mul(half, pair))
    elif not cumulative:
        _simpson(r.backward, y, h, g, n, in_x, dy, dh)
    else:
        # interval t: the parabola through t, t + 1, t + 2 for an even t with a sample after it, else through t - 1, t, t + 1
        var even = _parity(r.backward, n - 1)
        if n % 2 == 0:  # (the last interval, an even t here, has no sample after it)
            even = r.backward.pad(r.backward.narrow(even, 0, 0, n - 2), 0, 0, 1)
        var ones = r.backward.full([n - 1], Float32(1))
        var odd = r.backward.sub(ones, even)
        var text = String("u=d/(d+e);v=u*d/e;G*d/6*((3-u)*a+(3+v+u)*b-v*c)")
        for way in range(2):  # small-loop(forward and backward)
            var weight = r.backward.mul(g, even if way == 0 else odd)
            weight = r.backward.narrow(weight, -1, way, n - 2)
            var width = r.backward.narrow(h, -1, way, n - 2)
            var other = r.backward.narrow(h, -1, 1 - way, n - 2)
            var first = 2 * way  # where a, b and c begin: (0, 1, 2) forward, (2, 1, 0) backward
            _panel(r.backward, text, [String("a"), String("b"), String("c")], [first, 1, 2 - first], String("d"),
                   String("e"), width, other, way, 1 - way, weight, y, n, 1, in_x, dy, dh)
    var total = dy[0]
    for k in range(1, len(dy)):  # small-loop(the terms' places: at most six)
        total = r.backward.add(total, dy[k])
    r.give(iy, _from_last(r.backward, _spread(r.backward, total, _with(call, axis, rank, iy)), axis))
    if in_x:
        var slope = dh[0]
        for k in range(1, len(dh)):  # small-loop(as above)
            slope = r.backward.add(slope, dh[k])
        # x_i ends interval i - 1 and begins interval i
        var dx = r.backward.sub(r.backward.pad(slope, -1, 1, 0), r.backward.pad(slope, -1, 0, 1))
        if along == 1:
            dx = _from_last(r.backward, dx, axis)
        r.give(ix, dx)
    return True


def _with(call: RuleCall, axis: Int, rank: Int, i: Int) -> List[Int]:
    """Input i's extents with `axis` last."""
    var dims = List[Int]()
    for k in range(rank):  # small-loop(the axes)
        if k != axis:
            dims.append(call.in_shapes[i].d[k])
    dims.append(call.in_shapes[i].d[axis])
    return dims^


def _parity(mut p: RuleProgram, n: Int) raises -> Int:
    """1, 0, 1, 0, ..: n of them."""
    var pairs = (n + 1) // 2
    var ones = p.full([pairs, 1], Float32(1))
    var pattern = p.pad(ones, 1, 0, 1)
    return p.narrow(p.reshape(pattern, [2 * pairs]), 0, 0, n)


def _every_other(mut p: RuleProgram, v: Int, start: Int, count: Int, step: Int) raises -> Int:
    """`count` places of the last axis from `start`, `step` (1 or 2) apart."""
    if step == 1:
        return p.narrow(v, -1, start, count)
    # (count pairs; the last pair's second place may lie past the end: it is dropped)
    var length = 2 * count
    var have = p.dim(v, -1) - start
    var piece = p.narrow(v, -1, start, min(length, have))
    piece = p.fit(piece, -1, length)
    var dims = p.dims(piece)
    dims[len(dims) - 1] = count
    dims.append(2)
    var pairs = p.reshape(piece, dims)
    var one = p.narrow(pairs, -1, 0, 1)
    _ = dims.pop()
    return p.reshape(one, dims)


def _put_every_other(mut p: RuleProgram, v: Int, start: Int, step: Int, n: Int) raises -> Int:
    """The adjoint of `_every_other`: v's last axis laid at start, start + step, .. of n zeros."""
    var count = p.dim(v, -1)
    if step == 1:
        return p.pad(v, -1, start, n - start - count)
    var dims = p.dims(v)
    dims.append(1)
    var pairs = p.pad(p.reshape(v, dims), -1, 0, 1)
    _ = dims.pop()
    dims[len(dims) - 1] = 2 * count
    var laid = p.reshape(pairs, dims)
    return p.pad(laid, -1, start, n - start - 2 * count)


def _panel(
    mut p: RuleProgram, text: String, samples: List[String], starts: List[Int], d: String, e: String, width: Int,
    other: Int, width_at: Int, other_at: Int, weight: Int, y: Int, n: Int, step: Int, in_x: Bool, mut dy: List[Int],
    mut dh: List[Int],
) raises:
    """One family of terms: `text` over the samples named, term t's sample k at starts[k] + step t, and the two widths d
    and e (`width`, `other`, at width_at, other_at + step t) times the terms' weights G. What it gives y and the widths."""
    var count = p.dim(weight, -1)
    var names: List[String] = [String("G"), d.copy(), e.copy()]
    var values: List[Int] = [weight, width, other]
    var none = p.full([1], Float32(0))
    for k in range(len(samples)):  # small-loop(three samples)
        names.append(samples[k].copy())
        values.append(_every_other(p, y, starts[k], count, step) if in_x else none)  # (the slopes in y read no sample)
    var by = samples.copy()
    if in_x:
        by.append(d.copy())
        by.append(e.copy())
    var made = _formula(p, text, names, values, by)
    var whole = p.dims(weight)
    for k in range(len(samples)):  # small-loop(as above)
        dy.append(_put_every_other(p, _spread(p, made[k], whole), starts[k], step, n))
    if in_x:
        dh.append(_put_every_other(p, _spread(p, made[len(samples)], whole), width_at, step, n - 1))
        dh.append(_put_every_other(p, _spread(p, made[len(samples) + 1], whole), other_at, step, n - 1))


def _simpson(mut p: RuleProgram, y: Int, h: Int, g: Int, n: Int, in_x: Bool, mut dy: List[Int], mut dh: List[Int]) raises:
    """simpson: the panels over samples 2t, 2t + 1, 2t + 2, and for an even n Cartwright's correction of the last interval
    (n = 2: the trapezoid). A quotient whose divisor is 0 is 0, as the body's."""
    var panels = (n - 1) // 2
    if panels > 0:
        var weight = p.narrow(g, -1, 0, panels)
        var first = _every_other(p, h, 0, panels, 2)
        var second = _every_other(p, h, 1, panels, 2)
        var text = String("Q=where(eq(e,0),0,d/e);I=where(eq(d,0),0,e/d);P=where(eq(d*e,0),0,(d+e)/(d*e));")
        text += "G*(d+e)/6*(a*(2-I)+b*(d+e)*P+c*(2-Q))"
        _panel(p, text, [String("a"), String("b"), String("c")], [0, 1, 2], String("d"), String("e"), first, second, 0, 1,
               weight, y, n, 2, in_x, dy, dh)
    if n % 2 != 0:
        return
    var one = p.narrow(g, -1, 0, 1)
    if n == 2:
        var width = p.narrow(h, -1, 0, 1)
        _panel(p, String("G*0.5*d*(a+b)+0*e"), [String("a"), String("b")], [0, 1], String("d"), String("e"), width, width,
               0, 0, one, y, n, 1, in_x, dy, dh)
        return
    var text = String("A=where(eq(d+e,0),0,(2*e*e+3*d*e)/(6*(d+e)));B=where(eq(d,0),0,(e*e+3*d*e)/(6*d));")
    text += "E=where(eq(d*(d+e),0),0,e*e*e/(6*d*(d+e)));G*(A*c+B*b-E*a)"
    _panel(p, text, [String("a"), String("b"), String("c")], [n - 3, n - 2, n - 1], String("d"), String("e"),
           p.narrow(h, -1, n - 3, 1), p.narrow(h, -1, n - 2, 1), n - 3, n - 2, one, y, n, 1, in_x, dy, dh)


# ================================================================================================ utils.extmath
def _extmath(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var name = call.name.copy()
    if name == "utils.extmath.cartesian":
        # column j holds array j's elements: the sum of the gradient over the other arrays' places
        var sizes = List[Int]()
        for j in range(len(call.array_keys)):  # small-loop(the arrays)
            sizes.append(call.in_shapes[call.array_inputs[j]].count())
        var many = len(sizes)
        if many > 7:
            return False
        var g = r.gradient()
        for j in range(many):  # small-loop(as above)
            var column = r.backward.narrow(g, 1, j, 1)
            var grid = r.backward.reshape(column, sizes)
            var others = List[Int]()
            for k in range(many):  # small-loop(as above)
                if k != j:
                    others.append(k)
            var total = r.backward.sum(grid, others)
            r.give(call.array_inputs[j], r.backward.reshape(total, call.in_shapes[call.array_inputs[j]].dims()))
        return True
    if name == "utils.extmath.safe_sparse_dot":
        # a a row and b a column where they are vectors: da = G b^T, db = a^T G
        var ia = call.array("a")
        var ib = call.array("b")
        if len(call.array_keys) != 2 or ia < 0 or ib < 0:
            return False
        var ra = call.in_shapes[ia].ndim
        var rb = call.in_shapes[ib].ndim
        if ra < 1 or ra > 2 or rb < 1 or rb > 2:
            return False
        var inner = call.in_shapes[ib].d[0]
        var rows = call.in_shapes[ia].count() // inner
        var columns = call.in_shapes[ib].count() // inner
        var a = r.keep_input(ia) if r.wants(ib) else -1
        var b = r.keep_input(ib) if r.wants(ia) else -1
        var g = r.backward.reshape(r.gradient(), [rows, columns])
        if r.wants(ia):
            b = r.backward.reshape(r.backward.values(b, call.in_ids[ib]), [inner, columns])
            var da = r.backward.matmul(g, r.backward.transpose(b))
            r.give(ia, r.backward.reshape(da, call.in_shapes[ia].dims()))
        if r.wants(ib):
            a = r.backward.reshape(r.backward.values(a, call.in_ids[ia]), [rows, inner])
            var db = r.backward.matmul(r.backward.transpose(a), g)
            r.give(ib, r.backward.reshape(db, call.in_shapes[ib].dims()))
        return True
    if name == "utils.extmath.svd_flip":
        # each column of u and row of v times one sign, which stays as it is under a small step
        var iu = call.array("u")
        var iv = call.array("v")
        var own = iu if call.output == 0 else iv
        var by_u = call.truth("u_based_decision", True)
        var deciding = iu if by_u else iv
        if own < 0 or deciding < 0:
            return False
        var along: List[Int] = [0 if by_u else 1]
        var gd = r.guard.values(deciding, call.in_ids[deciding])
        var top = r.guard.largest(gd, along)
        var low = r.guard.largest(r.guard.scale(gd, Float32(-1)), along)
        r.refuse_if(r.guard.compare(RULE_EQ, top, low),
                    String("a vector's largest entries have both signs, or it is 0, where its sign jumps"))
        if not r.wants(own):
            r.zero_rest()  # (the other one gives signs alone: 0, said so; lane w927)
            return True
        var x = r.keep_input(own)
        var y = r.keep_answer()
        var g = r.gradient()
        ref p = r.backward
        var signs = p.sign(p.sum(p.mul(p.values(x, call.in_ids[own]), y), [call.output]))
        r.give(own, p.mul(g, signs))
        # (u and v of one factorization both require a gradient: the one that is not this answer gives it signs at most, so its
        # gradient is 0. Lane w927a: it was given nothing, and a backward through svd_flip(*svd(a)) was refused by its name)
        r.zero_rest()
        return True
    if len(call.array_keys) != 1 or call.in_ids[0]:
        return False
    var dims = call.in_shapes[0].dims()
    if name == "utils.extmath.softmax":
        if len(dims) != 2:
            return False
        var y = r.keep_answer()
        var g = r.gradient()
        if dims[1] <= ROW_LINE_MOST:
            var shape = r.backward.shapes[g]
            r.give(0, r.backward.node(OPS_ROW_ADJOINT, [y, g], [ROW_ADJOINT_SOFTMAX, 1], List[Float32](), shape))
            return True
        var weighed = r.backward.mul(g, y)
        var pulled = r.backward.mul(y, r.backward.sum(weighed, [1]))
        r.give(0, r.backward.sub(weighed, pulled))
        return True
    if name == "utils.extmath.squared_norm":
        var x = r.keep_input(0)
        var g = r.gradient()
        r.give(0, r.backward.scale(r.backward.mul(x, g), Float32(2)))
        return True
    if name == "utils.extmath.row_norms":
        if len(dims) != 2:
            return False
        var squared = call.truth("squared", False)
        var x = r.keep_input(0)
        var y = -1 if squared else r.keep_answer()
        var g = r.backward.reshape(r.gradient(), [dims[0], 1])
        if squared:
            r.give(0, r.backward.scale(r.backward.mul(x, g), Float32(2)))
            return True
        r.refuse_answer(True, String("a row has norm 0, where the norm has no derivative"))
        r.give(0, r.backward.div(r.backward.mul(x, g), r.backward.reshape(y, [dims[0], 1])))
        return True
    if name == "utils.extmath.fast_logdet":
        # d log det A = tr(A^-1 dA)
        r.refuse_answer(False, String("the determinant is not positive, where its logarithm has no derivative"))
        var a = r.keep_input(0)
        var g = r.gradient()
        var inverse = r.backward.call(String("linalg.inv"), [a], String("\"a\": {\"@input\": 0}"), dims)
        r.give(0, r.backward.mul(r.backward.transpose(inverse), g))
        return True
    # make_nonnegative: X + (min_value - min X) where min X is below min_value, else X
    var x = r.keep_input(0)
    var g = r.gradient()
    var axes = List[Int]()
    for k in range(len(dims)):  # small-loop(the axes)
        axes.append(k)
    var floor_value = Float32(call.real("min_value", 0.0))
    # (the guard: a shift whose least element is there twice)
    var gx = r.guard.line(0)
    var least = r.guard.scale(r.guard.largest(r.guard.scale(gx, Float32(-1)), [0]), Float32(-1))
    var ties = r.guard.sum(r.guard.compare(RULE_EQ, gx, least), [0])
    var two = r.guard.compare(RULE_GT, ties, r.guard.number(ties, Float32(1)))
    var shifts = r.guard.compare(RULE_LT, least, r.guard.number(least, floor_value))
    r.refuse_if(r.guard.mul(two, shifts), String("two elements are the least, where the shift has no derivative"))
    var low = r.backward.scale(r.backward.largest(r.backward.scale(x, Float32(-1)), axes), Float32(-1))
    var moves = r.backward.compare(RULE_LT, low, r.backward.number(low, floor_value))
    var at = r.backward.compare(RULE_EQ, x, low)
    var pulled = r.backward.mul(r.backward.mul(at, moves), r.backward.sum(g, axes))
    r.give(0, r.backward.sub(g, pulled))
    return True


# ================================================================================================ Voigt's profile
def _voigt(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """V = Re w(z) / (sigma sqrt(2 pi)), z = (x + i gamma) / (sigma sqrt 2), w' = -2 z w + 2 i / sqrt(pi):
        dV/dx = Re w' / (2 sqrt(pi) sigma^2),  dV/dgamma = -Im w' / (2 sqrt(pi) sigma^2),
        dV/dsigma = sigma d2V/dx2 = Re w'' / (2 sqrt(2 pi) sigma^2),  w'' = -2 w - 2 z w'.
    w is special.wofz of a complex argument, which the session has no value for: rfft of (x, -gamma, 0, 0) / (sigma sqrt 2)
    holds z at frequency 1 (x - gamma, x + i gamma, x + gamma), and wofz reads the transform's own complex field.
    The terms of w' and w'' cancel as |z| grows (|z|^4 units of the last place of w''; 4e-5 of it at |z| = 4.5), so from |z| =
    1.5 on they are taken from the integral w = (i / pi) I, I = integral exp(-t^2) / (z - t) dt, by the trapezoidal rule with
    step h = 3/4 at t = (n + a) h, whose derivatives have nothing to cancel: with r = x + i gamma and S = sigma sqrt 2,
        dV/dx - i dV/dgamma = -i h pi^(-3/2) sum exp(-t^2) / (r - S t)^2,
        dV/dsigma = Re(2 i sigma h pi^(-3/2) sum exp(-t^2) / (r - S t)^3),
    the Cauchy law's at sigma = 0. The rule's error is exp(-pi^2 / h^2) = 2e-8 once the pole at t = z is accounted for: for
    Im z < pi / h, w has the further term C = 2 exp(-z^2) / (1 - exp(-2 pi i (z / h - a))) (the residue of the kernel whose
    poles are the nodes). a is 0, or 1/2 where Re z lies within h / 4 of a node, so that neither part is large. At gamma = 0 C
    holds the whole real part, and the normal density's own derivatives are taken."""
    var ix = call.array("x")
    var js = call.array("sigma")
    var jg = call.array("gamma")
    if len(call.array_keys) != 3 or ix < 0 or js < 0 or jg < 0:
        return False
    # both widths 0 at x = 0 is a unit mass; a negative width has no law
    var flag = r.guard.sum(r.bad_answer(False), [0])
    for e in range(2):  # small-loop(the two widths)
        var i = js if e == 0 else jg
        var width = r.guard.line(r.guard.values(i, call.in_ids[i]))
        var below = r.guard.compare(RULE_LT, width, r.guard.number(width, Float32(0)))
        flag = r.guard.add(flag, r.guard.sum(below, [0]))
    r.refuse_if(flag, String("the profile is a point mass there, or a width is negative"))
    var x = r.keep_input(ix)
    var s = r.keep_input(js)
    var c = r.keep_input(jg)
    var y = r.keep_answer()
    var g = r.gradient()
    ref p = r.backward
    var dims = call.out_shape.dims()
    var m = call.out_shape.count()
    var column: List[Int] = [m, 1]
    x = p.reshape(_spread(p, p.values(x, call.in_ids[ix]), dims), column)
    s = p.reshape(_spread(p, p.values(s, call.in_ids[js]), dims), column)
    c = p.reshape(_spread(p, p.values(c, call.in_ids[jg]), dims), column)
    # N: |z| < 1.5. z's parts, 0 elsewhere (so that nothing infinite is transformed)
    var names: List[String] = [String("x"), String("s"), String("c"), String("G"), String("R")]
    var values: List[Int] = [x, s, c, p.reshape(g, column), p.reshape(y, column)]
    var near = String("S=1.4142135623730951*s;N=lt(x*x+c*c,4.5*s*s);")
    var parts = _formula(p, near + "D=where(N,S,1);where(N,x/D,0)&where(N,-c/D,0)", names, values, List[String]())
    var transformed = p.call(String("fft.rfft"), [p.join([parts[0], parts[1]], 1)],
                             String("\"x\": {\"@input\": 0}, \"n\": 4"), [m, 3, 2])
    var faddeeva = p.call(String("special.wofz"), [transformed], String("\"z\": {\"@input\": 0}"), [m, 3, 2])
    var here = p.narrow(faddeeva, 1, 1, 1)
    # Q: the pole counts. f: where z / h stands between two whole numbers, H the nodes' shift a, 0 or 1/2
    var pole = near + "Q=where(N,0,gt(s,0)*lt(c,4.1887902047863905*S)*lt(x*x,100*S*S));D=where(Q,S,1);a=where(Q,x/D,0);"
    pole += "f=a/0.75-floor(a/0.75);H=where(ge(f,0.25)*le(f,0.75),0,0.5);"
    # the sums over the nodes: i + i j = 1 / (r - S t), its square and its cube
    names.append(String("n"))
    values.append(p.reshape(p.sub(_counting(p, 12), p.full([12], Float32(6))), [1, 12]))
    var terms = _formula(p, pole + "t=0.75*(n+H);l=exp(-t*t);X=x-S*t;M=where(N,1,X*X+c*c);i=X/M;j=-c/M;"
                         + "k=i*i-j*j;o=2*i*j;l*k&l*o&l*(k*j+o*i)", names, values, List[String]())
    var sums: List[String] = [String("A"), String("B"), String("C")]
    for e in range(3):  # small-loop(the three sums)
        names.append(sums[e].copy())
        values.append(p.sum(terms[e], [1]))
    names.append(String("U"))
    values.append(p.reshape(p.narrow(here, 2, 0, 1), column))
    names.append(String("V"))
    values.append(p.reshape(p.narrow(here, 2, 1, 1), column))
    # C = 2 exp(-z^2) K, K = u + i v = 1 / (1 - T (cos y - i sin y)); K' = - i w (K^2 - K), K'' = - w^2 (2 K - 1)(K^2 - K),
    # w = 2 pi / h, K^2 - K = p + i q; C' = 2 exp(-z^2) (K' - 2 z K) = 2 exp(-z^2) (d1 + i e1),
    # C'' = 2 exp(-z^2) (K'' - 4 z K' + (4 z^2 - 2) K) = 2 exp(-z^2) (d2 + i e2)
    var text = pole + "b=where(Q,c/D,0);T=exp(8.377580409572781*b);y=6.283185307179586*(f-H);g=1-T*cos(y);h=T*sin(y);"
    text += "O=g*g+h*h;u=g/O;v=-h/O;p=u*u-v*v-u;q=2*u*v-v;d0=8.377580409572781*q;e0=-8.377580409572781*p;"
    text += "d1=d0-2*(a*u-b*v);e1=e0-2*(a*v+b*u);z1=4*(a*a-b*b)-2;z2=8*a*b;"
    text += "d2=-70.18385351885712*((2*u-1)*p-2*v*q)-4*(a*d0-b*e0)+z1*u-z2*v;"
    text += "e2=-70.18385351885712*((2*u-1)*q+2*v*p)-4*(a*e0+b*d0)+z1*v+z2*u;"
    text += "L=exp(b*b-a*a)/(D*D);P=L*cos(2*a*b);Y=L*sin(2*a*b);"
    # near: a + i b = z; w = U + i V; w' = E + i F; Re w'' = -2 U - 2 (a E - b F)
    text += "I=where(N,S,1);aa=x/I;bb=c/I;E=-2*(aa*U-bb*V);F=1.1283791670955126-2*(aa*V+bb*U);"
    text += "J=0.5641895835477563/(I*I);K=0.3989422804014327/(I*I);"
    text += "Z=eq(c,0)*gt(s,0);W=where(Z,s,1);"
    # h / pi^(3/2) = 0.13469034159387492; 2 / sqrt(pi) and 2 / sqrt(2 pi) before C' and C''
    text += "G*where(Z,-x*R/(W*W),where(N,J*E,0.13469034159387492*B+where(Q,1.1283791670955126*(d1*P+e1*Y),0)))&"
    text += "G*where(Z,R*(x*x/(W*W)-1)/W,where(N,K*(-2*U-2*(aa*E-bb*F)),"
    text += "-0.26938068318774984*s*C+where(Q,0.7978845608028654*(d2*P+e2*Y),0)))&"
    text += "G*where(N,-J*F,0.13469034159387492*A-where(Q,1.1283791670955126*(e1*P-d1*Y),0))"
    var made = _formula(p, text, names, values, List[String]())
    r.give(ix, p.reshape(made[0], dims))
    r.give(js, p.reshape(made[1], dims))
    r.give(jg, p.reshape(made[2], dims))
    return True


def _zetac(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """zeta'(s). The library answers zeta and not its derivative, so it is differentiated here from the Euler-Maclaurin sum
    of zeta (DLMF 25.2.9 with N = 8 and three Bernoulli terms, good to float32 for s >= 0); for s < 0 from the functional
    equation zeta(s) = A sin(pi s / 2) zeta(v), v = 1 - s, A = 2 (2 pi)^-v Gamma(v), the sine of s less a multiple of 4."""
    if len(call.array_keys) != 1 or call.array("x") < 0:
        return False
    r.refuse_answer(False, String("zeta has a pole at 1, or the answer is not finite"))
    var s = r.keep_input(0)
    var g = r.gradient()
    ref p = r.backward
    s = p.values(s, call.in_ids[0])
    var v = _formula(p, String("where(lt(s,0),1-s,s)"), [String("s")], [s], List[String]())[0]
    var text = String("T=exp(-2.0794415416798357*v);")
    var logs: List[String] = [String("0.6931471805599453"), String("1.0986122886681098"), String("1.3862943611198906"),
                              String("1.6094379124341003"), String("1.791759469228055"), String("1.9459101490553132")]
    var terms = String("1")
    for k in range(6):  # small-loop(the logarithms of 2 .. 7)
        terms += "+exp(-" + logs[k] + "*v)"
    text += terms + "+0.5*T+8*T/(v-1)+T*v*(0.010416666666666666+(v+1)*(v+2)*(-0.0000027126736111111"
    text += "+(v+3)*(v+4)*0.00000000100917810346))"
    var value = _formula(p, text, [String("v")], [v], List[String]())[0]
    var slope = _formula(p, text, [String("v")], [v], [String("v")])[0]
    var whole = String("r=s-4*floor(0.25*s);A=2*exp(lgamma(v)-1.8378770664093453*v);S=sin(1.5707963267948966*r);")
    whole += "G*where(lt(s,0),A*(S*((1.8378770664093453-digamma(v))*z-q)+1.5707963267948966*cos(1.5707963267948966*r)*z),q)"
    var made = _formula(p, whole, [String("s"), String("v"), String("z"), String("q"), String("G")], [s, v, value, slope, g],
                        List[String]())
    r.give(0, made[0])
    return True


# ================================================================================================ astro: attitude
def _quat(mut p: RuleProgram, a: Int, b: Int) raises -> Int:
    """The library's quaternion product of (items, 4) values, (x, y, z, w)."""
    return p.call(String("astro.quaternion_multiply"), [a, b], String("\"p\": {\"@input\": 0}, \"q\": {\"@input\": 1}"),
                  [max(p.dim(a, 0), p.dim(b, 0)), 4])


def _turn(mut p: RuleProgram, q: Int, v: Int, inverse: Bool) raises -> Int:
    return p.call(String("astro.quaternion_rotate"), [q, v],
                  String("\"q\": {\"@input\": 0}, \"vectors\": {\"@input\": 1}, \"inverse\": ")
                  + ("true" if inverse else "false"), [max(p.dim(q, 0), p.dim(v, 0)), 3])


def _conjugate(mut p: RuleProgram, q: Int) raises -> Int:
    var vector = p.scale(p.narrow(q, -1, 0, 3), Float32(-1))
    return p.join([vector, p.narrow(q, -1, 3, 1)], -1)


def _pure(mut p: RuleProgram, v: Int) raises -> Int:
    """A vector as a quaternion of scalar part 0."""
    return p.pad(v, -1, 0, 1)


def _scalar_last(mut p: RuleProgram, q: Int, first: Bool) raises -> Int:
    if not first:
        return q
    return p.join([p.narrow(q, -1, 1, 3), p.narrow(q, -1, 0, 1)], -1)


def _scalar_back(mut p: RuleProgram, q: Int, first: Bool) raises -> Int:
    if not first:
        return q
    return p.join([p.narrow(q, -1, 3, 1), p.narrow(q, -1, 0, 3)], -1)


def _rows(mut p: RuleProgram, v: Int, width: Int) raises -> Int:
    """v as (items, width)."""
    return p.reshape(v, [p.shapes[v].count() // width, width])


def _items_sum(mut r: RuleBuild, i: Int, v: Int, width: Int) raises:
    """`give` of (items, width) to an input of one item, or of as many."""
    var g = v
    if r.forward.shapes[i].count() == width and r.backward.dim(g, 0) != 1:
        g = r.backward.sum(g, [0])
    r.give(i, r.backward.reshape(g, r.forward.shapes[i].dims()))


def _basis(mut p: RuleProgram, axis: Int) raises -> Int:
    """The unit vector of an axis, (1, 3)."""
    var one = p.full([1, 1], Float32(1))
    return p.pad(one, 1, axis, 2 - axis)


def _about(mut p: RuleProgram, q: Int, v: Int, g: Int, y: Int, inverse: Bool) raises -> Int:
    """The gradient in q of <g, y>, y the vector v turned by q / |q|: y |q|^2 = q v q*, bilinear in q, so it is
    -2 (g q v + q <g, y>) / |q|^2 (turned backwards: v q g for g q v)."""
    var left = _pure(p, v if inverse else g)
    var right = _pure(p, g if inverse else v)
    var product = _quat(p, _quat(p, left, q), right)
    var along = p.sum(p.mul(g, y), [1])
    var total = p.add(product, p.mul(q, along))
    var size = p.sum(p.mul(q, q), [1])
    return p.scale(p.div(total, size), Float32(-2))


def _euler_axes(mut p: RuleProgram, sequence: String, angles: Int, q: Int, degrees: Bool) raises -> List[Int]:
    """The axis each angle of the sequence turns about, in the outer frame, (items or 1, 3), in the angles' order. Applied
    from the outside in, the first axis is its own, the last one is turned by the whole rotation q, and one between by the
    first elementary rotation. An intrinsic sequence (upper case) stands in that order, an extrinsic one in the other."""
    var view = sequence.as_bytes()
    var count = len(view)
    var extrinsic = Int(view[0]) >= ord("a")
    var base = ord("x") if extrinsic else ord("X")
    var turned = List[Int](length=count, fill=-1)
    for place in range(count):  # small-loop(at most three angles)
        var k = count - 1 - place if extrinsic else place
        var axis = _basis(p, Int(view[k]) - base)
        if place == 0:
            turned[k] = axis
        elif place == count - 1:
            turned[k] = _turn(p, q, axis, False)
        else:
            var outer = count - 1 if extrinsic else 0
            var letters: List[String] = [String("x"), String("y"), String("z")]
            var angle = p.line(p.narrow(angles, 1, outer, 1))  # (items,): of a column the function answers (items, 1, 4)
            var first = p.call(String("astro.euler_to_quaternion"), [angle],
                               String("\"seq\": \"") + letters[Int(view[outer]) - base] + "\", \"angles\": {\"@input\": 0}"
                               + ", \"degrees\": " + ("true" if degrees else "false"), [p.dim(angles, 0), 4])
            turned[k] = _turn(p, first, axis, False)
    return turned^


def _attitude(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var name = call.name.copy()
    var first = call.truth("scalar_first", False)
    if name == "astro.quaternion_multiply":
        # <g, p q> = <g q*, p> = <p* g, q>
        var ip = call.array("p")
        var iq = call.array("q")
        if ip < 0 or iq < 0:
            return False
        var a = r.keep_input(ip) if r.wants(iq) else -1
        var b = r.keep_input(iq) if r.wants(ip) else -1
        var g = _scalar_last(r.backward, _rows(r.backward, r.gradient(), 4), first)
        if r.wants(ip):
            b = _scalar_last(r.backward, _rows(r.backward, r.backward.values(b, call.in_ids[iq]), 4), first)
            var dp = _quat(r.backward, g, _conjugate(r.backward, b))
            _items_sum(r, ip, _scalar_back(r.backward, dp, first), 4)
        if r.wants(iq):
            a = _scalar_last(r.backward, _rows(r.backward, r.backward.values(a, call.in_ids[ip]), 4), first)
            var dq = _quat(r.backward, _conjugate(r.backward, a), g)
            _items_sum(r, iq, _scalar_back(r.backward, dq, first), 4)
        return True
    if name == "astro.quaternion_rotate":
        var iq = call.array("q")
        var iv = call.array("vectors")
        if iq < 0 or iv < 0:
            return False
        r.refuse_answer(False, String("a quaternion is 0, or an argument is not finite"))
        var inverse = call.truth("inverse", False)
        var q = r.keep_input(iq)
        var v = r.keep_input(iv) if r.wants(iq) else -1
        var y = r.keep_answer() if r.wants(iq) else -1
        var g = _rows(r.backward, r.gradient(), 3)
        q = _scalar_last(r.backward, _rows(r.backward, r.backward.values(q, call.in_ids[iq]), 4), first)
        if r.wants(iv):
            _items_sum(r, iv, _turn(r.backward, q, g, not inverse), 3)
        if r.wants(iq):
            v = _rows(r.backward, r.backward.values(v, call.in_ids[iv]), 3)
            var dq = _about(r.backward, q, v, g, _rows(r.backward, y, 3), inverse)
            _items_sum(r, iq, _scalar_back(r.backward, dq, first), 4)
        return True
    if name == "astro.quaternion_to_matrix":
        # column j of the matrix is the j-th unit vector turned
        r.refuse_answer(False, String("a quaternion is 0, or an argument is not finite"))
        var q = r.keep_input(0)
        var y = r.keep_answer()
        var g = r.gradient()
        var items = r.backward.shapes[g].count() // 9
        q = _scalar_last(r.backward, _rows(r.backward, q, 4), first)
        g = r.backward.reshape(g, [items, 3, 3])
        y = r.backward.reshape(y, [items, 3, 3])
        var total = -1
        for j in range(3):  # small-loop(the matrix's columns)
            var gj = r.backward.reshape(r.backward.narrow(g, 2, j, 1), [items, 3])
            var yj = r.backward.reshape(r.backward.narrow(y, 2, j, 1), [items, 3])
            var part = _about(r.backward, q, _basis(r.backward, j), gj, yj, False)
            total = part if total < 0 else r.backward.add(total, part)
        _items_sum(r, 0, _scalar_back(r.backward, total, first), 4)
        return True
    if name == "astro.matrix_to_quaternion":
        return _from_matrix(call, r, first)
    if name == "astro.quaternion_slerp":
        return _slerp(call, r, first)
    var sequence = call.text("seq", String(""))
    var many = sequence.byte_length()
    if many < 1 or many > 3:
        return False
    var degrees = call.truth("degrees", False)
    if name == "astro.euler_to_quaternion":
        # dq = (u_k / 2) q for a small turn of angle k about its axis u_k: d angle_k = <u_k, Im(g q*)> / 2
        var i = call.array("angles")
        if i < 0 or call.in_shapes[i].count() % many != 0:
            return False
        var angles = r.keep_input(i)
        var y = r.keep_answer()
        var g = _scalar_last(r.backward, _rows(r.backward, r.gradient(), 4), first)
        angles = _rows(r.backward, angles, many)
        var q = _scalar_last(r.backward, _rows(r.backward, y, 4), first)
        var turned = _euler_axes(r.backward, sequence, angles, q, degrees)
        var pulled = r.backward.narrow(_quat(r.backward, g, _conjugate(r.backward, q)), 1, 0, 3)
        var parts = List[Int]()
        for k in range(many):  # small-loop(at most three angles)
            parts.append(r.backward.sum(r.backward.mul(pulled, turned[k]), [1]))
        var d = r.backward.scale(r.backward.join(parts, 1), Float32(0.5) * (_DEG if degrees else Float32(1)))
        r.give(i, r.backward.reshape(d, call.in_shapes[i].dims()))
        return True
    if name != "astro.quaternion_to_euler" or many != 3:
        return False
    # The turn d phi = sum_k u_k d angle_k and d phi = 2 Im(dq q*) / |q|^2: with l the solution of U^T l = G (by cross
    # products over the determinant), the gradient of q is 2 (l q) / |q|^2. U is singular in gimbal lock: the middle angle
    # at 0 or a half turn (a sequence that returns to its first axis), or at a quarter turn
    var view = sequence.as_bytes()
    var symmetric = view[0] == view[2]
    var middle = r.guard.narrow(_rows(r.guard, 1, 3), 1, 1, 1)
    middle = r.guard.scale(middle, _DEG if degrees else Float32(1))
    var size = r.guard.abs(r.guard._unary(_OP_SIN if symmetric else _OP_COS, middle))
    var fails = r.guard.sum(r.guard.compare(RULE_LE, size, r.guard.number(size, Float32(2e-6))), [0])
    r.refuse_if(r.guard.add(fails, r.guard.sum(r.bad_answer(False), [0])),
                String("the rotation is in gimbal lock, where the first and third angles have no derivative of their own, or a "
                       "quaternion is 0"))
    var q = r.keep_input(0)
    var y = r.keep_answer()
    var g = _rows(r.backward, r.gradient(), 3)
    q = _scalar_last(r.backward, _rows(r.backward, q, 4), first)
    var turned = _euler_axes(r.backward, sequence, _rows(r.backward, y, 3), q, degrees)
    var names = List[String]()
    var values = List[Int]()
    var letters: List[String] = [String("a"), String("b"), String("c")]
    var ends: List[String] = [String("x"), String("y"), String("z")]
    for k in range(3):  # small-loop(the angles)
        names.append(String("G") + letters[k])
        values.append(r.backward.narrow(g, 1, k, 1))
        for d in range(3):  # small-loop(the axes)
            names.append(letters[k] + ends[d])
            values.append(r.backward.narrow(turned[k], 1, d, 1))
    var text = String("px=by*cz-bz*cy;py=bz*cx-bx*cz;pz=bx*cy-by*cx;qx=cy*az-cz*ay;qy=cz*ax-cx*az;qz=cx*ay-cy*ax;")
    text += "rx=ay*bz-az*by;ry=az*bx-ax*bz;rz=ax*by-ay*bx;D=ax*px+ay*py+az*pz;"
    text += "(Ga*px+Gb*qx+Gc*rx)/D&(Ga*py+Gb*qy+Gc*ry)/D&(Ga*pz+Gb*qz+Gc*rz)/D"
    var l = _formula(r.backward, text, names, values, List[String]())
    var items = r.backward.dim(g, 0)
    var column: List[Int] = [items, 1]
    var spread = r.backward.join([_spread(r.backward, l[0], column), _spread(r.backward, l[1], column),
                                  _spread(r.backward, l[2], column)], 1)
    var product = _quat(r.backward, _pure(r.backward, spread), q)
    var norm = r.backward.sum(r.backward.mul(q, q), [1])
    var dq = r.backward.scale(r.backward.div(product, norm), Float32(2) * (_RAD if degrees else Float32(1)))
    _items_sum(r, 0, _scalar_back(r.backward, dq, first), 4)
    return True


def _from_matrix(call: RuleCall, mut r: RuleBuild, first: Bool) raises -> Bool:
    """matrix_to_quaternion (astro/attitude.mojo matrix_to_quat_item): the largest of the diagonal and the trace picks which
    of the four forms is normalised. The gradient is that form's, the derivative of the numbers the function computes for a
    matrix with nine free entries."""
    var m = r.keep_input(0)
    var g = _scalar_last(r.backward, _rows(r.backward, r.gradient(), 4), first)
    m = _rows(r.backward, m, 9)
    var names = List[String]()
    var values = List[Int]()
    var by = List[String]()
    var letters: List[String] = [String("A"), String("B"), String("C"), String("D"), String("E"), String("F"), String("H"),
                                 String("I"), String("J")]
    for k in range(9):  # small-loop(the matrix's entries)
        names.append(letters[k].copy())
        by.append(letters[k].copy())
        values.append(r.backward.narrow(m, 1, k, 1))
    var parts: List[String] = [String("Gx"), String("Gy"), String("Gz"), String("Gw")]
    for k in range(4):  # small-loop(a quaternion's words)
        names.append(parts[k].copy())
        values.append(r.backward.narrow(g, 1, k, 1))
    # the matrix: A B C / D E F / H I J
    var text = String("T=A+E+J;c1=gt(E,A);m1=where(c1,E,A);c2=gt(J,m1);m2=where(c2,J,m1);c3=gt(T,m2);")
    text += "x=where(c3,I-F,where(c2,C+H,where(c1,B+D,1-T+2*A)));y=where(c3,C-H,where(c2,F+I,where(c1,1-T+2*E,D+B)));"
    text += "z=where(c3,D-B,where(c2,1-T+2*J,where(c1,I+F,H+C)));w=where(c3,1+T,where(c2,D-B,where(c1,C-H,I-F)));"
    text += "(Gx*x+Gy*y+Gz*z+Gw*w)/sqrt(x*x+y*y+z*z+w*w)"
    var made = _formula(r.backward, text, names, values, by)
    r.refuse_answer(False, String("a matrix gives no quaternion"))
    var column: List[Int] = [r.backward.dim(m, 0), 1]
    var entries = List[Int]()
    for k in range(9):  # small-loop(the matrix's entries)
        entries.append(_spread(r.backward, made[k], column))
    r.give(0, r.backward.reshape(r.backward.join(entries, 1), call.in_shapes[0].dims()))
    return True


def _slerp(call: RuleCall, mut r: RuleBuild, first: Bool) raises -> Bool:
    """quaternion_slerp (quat_slerp_item): A and B the unit quaternions, B negated when d = <A, B> < 0; above 0.9995 the
    normalised blend y = (1 - t) A + t B, else s0 A + s1 B, s0 = sin((1 - t) h) / sin h, s1 = sin(t h) / sin h, h = acos d.
    h is sqrt(1 - d^2) R_C(d^2, 1) (DLMF 19.2.17), special.elliprc's."""
    var ia = call.array("q0")
    var ib = call.array("q1")
    var it = call.array("t")
    if ia < 0 or ib < 0 or it < 0:
        return False
    # two rotations a half turn apart have two shortest arcs
    var ga = _rows(r.guard, r.guard.values(ia, call.in_ids[ia]), 4)
    var gb = _rows(r.guard, r.guard.values(ib, call.in_ids[ib]), 4)
    var dot = r.guard.sum(r.guard.mul(ga, gb), [1])
    var none = r.guard.sum(r.guard.compare(RULE_EQ, dot, r.guard.number(dot, Float32(0))), [0])
    r.refuse_if(r.guard.add(none, r.guard.sum(r.bad_answer(False), [0])),
                String("two rotations are a half turn apart, where the shortest arc jumps, or a quaternion is 0"))
    var a = r.keep_input(ia)
    var b = r.keep_input(ib)
    var t = r.keep_input(it)
    var y = r.keep_answer()
    var g = _scalar_last(r.backward, _rows(r.backward, r.gradient(), 4), first)
    ref p = r.backward
    a = _scalar_last(p, _rows(p, p.values(a, call.in_ids[ia]), 4), first)
    b = _scalar_last(p, _rows(p, p.values(b, call.in_ids[ib]), 4), first)
    t = _rows(p, p.values(t, call.in_ids[it]), 1)
    y = _scalar_last(p, _rows(p, y, 4), first)
    var na = p.sqrt(p.sum(p.mul(a, a), [1]))
    var nb = p.sqrt(p.sum(p.mul(b, b), [1]))
    a = p.div(a, na)
    b = p.div(b, nb)
    var d = p.sum(p.mul(a, b), [1])
    var side = p.sign(d)
    b = p.mul(b, side)
    d = p.mul(d, side)
    var names: List[String] = [String("d"), String("t"), String("P"), String("Q"), String("N"), String("Y")]
    var blend = p.add(p.mul(p.sub(p.number(t, Float32(1)), t), a), p.mul(t, b))
    var values: List[Int] = [d, t, p.sum(p.mul(g, a), [1]), p.sum(p.mul(g, b), [1]),
                             p.sqrt(p.sum(p.mul(blend, blend), [1])), p.sum(p.mul(g, y), [1])]
    # S = sin h; K = dL / dd through h; s0 and s1 the weights of g, k0 and k1 those of y (the blend's), W that of the other
    # unit quaternion, and dL / dt
    var text = String("L=gt(d,0.9995);S=where(L,1,sqrt((1-d)*(1+d)));h=S*elliprc(d*d,1);j=(1-t)*h;k=t*h;")
    text += "K=-((((1-t)*cos(j)*S-sin(j)*d)*P+(t*cos(k)*S-sin(k)*d)*Q)/(S*S*S));"
    text += "where(L,(1-t)/N,sin(j)/S)&where(L,t/N,sin(k)/S)&where(L,-(1-t)*Y/N,0)&where(L,-t*Y/N,0)&where(L,0,K)&"
    text += "where(L,((Q-P)-Y*Y1)/N,h*(cos(k)*Q-cos(j)*P)/S)"
    names.append(String("Y1"))
    var across = p.sub(b, a)
    values.append(p.sum(p.mul(y, across), [1]))
    var w = _formula(p, text, names, values, List[String]())
    var da = p.add(p.add(p.mul(w[0], g), p.mul(w[2], y)), p.mul(w[4], b))
    var db = p.add(p.add(p.mul(w[1], g), p.mul(w[3], y)), p.mul(w[4], a))
    # through the normalisations: (v - A <A, v>) / |q|
    da = p.div(p.sub(da, p.mul(a, p.sum(p.mul(a, da), [1]))), na)
    db = p.div(p.sub(db, p.mul(b, p.sum(p.mul(b, db), [1]))), nb)
    db = p.mul(db, side)
    _items_sum(r, ia, _scalar_back(r.backward, da, first), 4)
    _items_sum(r, ib, _scalar_back(r.backward, db, first), 4)
    _items_sum(r, it, w[5], 1)
    return True


# ================================================================================================ astro: frames
def _frame(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """Frames and geodesy (astro/geodesy.mojo, astro/orbit.mojo coe_to_rv): the answer is an expression of the arguments,
    differentiated as one. The way to geodetic coordinates is the inverse of geodetic2ecef: a step (e, n, u) of the point in
    its own local frame is a step (n / (M + h), e / ((N + h) cos lat), u) of its latitude, longitude and height."""
    var name = call.name.copy()
    var k = call.output
    if call.complex:
        return False
    var orbit = name == "astro.kepler_to_state"
    var degrees = call.truth("deg", not orbit)
    var scale = _DEG if degrees else Float32(1)
    var names = List[String]()
    var values = List[Int]()
    for j in range(len(call.array_keys)):  # small-loop(the node's array arguments)
        names.append(call.array_keys[j].copy())
        values.append(r.keep_input(call.array_inputs[j]))
    var to_geodetic = name.endswith("2geodetic")
    var others = List[Int]()  # the three geodetic answers (the ones not asked for are read from the same call)
    var azimuths = List[Int]()
    var out_dims = call.out_shape.dims()
    if to_geodetic:
        for o in range(3):  # small-loop(latitude, longitude, height)
            others.append(r.keep_answer() if o == k else r.keep_output(o, out_dims))
    if name == "astro.vincenty_inverse":
        if k != 0:
            return False
        azimuths.append(r.keep_output(1, out_dims))
        azimuths.append(r.keep_output(2, out_dims))
    # the function matches items by their order, whatever the shapes: every value is a column of items
    var g = _rows(r.backward, r.gradient(), 3 if orbit else 1)
    for j in range(len(values)):  # small-loop(the node's array arguments)
        values[j] = _rows(r.backward, r.backward.values(values[j], call.in_ids[call.array_inputs[j]]), 1)
        if _is_angle(names[j]):
            values[j] = r.backward.scale(values[j], scale)
    for o in range(len(others)):  # small-loop(as above)
        others[o] = _rows(r.backward, others[o], 1)
    for e in range(len(azimuths)):  # small-loop(the two azimuths)
        azimuths[e] = _rows(r.backward, azimuths[e], 1)
    if orbit:
        # the state's three words along a last axis: one weighted sum
        var axes: List[String] = [String("Gx"), String("Gy"), String("Gz")]
        for d in range(3):  # small-loop(the state's words)
            names.append(axes[d].copy())
            values.append(r.backward.narrow(g, 1, d, 1))
        var text = String("p=a*(1-ecc*ecc);cn=cos(nu);sn=sin(nu);co=cos(raan);so=sin(raan);cw=cos(argp);sw=sin(argp);")
        text += "ci=cos(inc);si=sin(inc);"
        if k == 0:
            text += "R=p/(1+ecc*cn);X=R*cn;Y=R*sn;"
        else:
            text += "R=sqrt(mu/p);X=-R*sn;Y=R*(ecc+cn);"
        text += "Gx*(X*(co*cw-so*sw*ci)-Y*(so*cw*ci+co*sw))+Gy*(X*(co*sw*ci+so*cw)+Y*(co*cw*ci-so*sw))+"
        text += "Gz*(X*sw*si+Y*cw*si)"
        names.append(String("mu"))
        values.append(r.backward.full([1], Float32(call.real("mu", 3.986004418e14))))
        r.refuse_answer(False, String("the elements give no finite state"))
        _give_formula(call, r, text, names, values, scale)
        return True
    names.append(String("G"))
    values.append(g)
    if name == "astro.earth_rotation_angle":
        # 2 pi (1 + the rate) a day, in the day and in the fraction; the whole turns are constants
        for j in range(len(call.array_keys)):  # small-loop(the two arguments)
            _give_items(call, r, call.array_inputs[j], r.backward.scale(g, Float32(6.300387486754831)))
        return True
    if name == "astro.eci_to_ecef" or name == "astro.ecef_to_eci":
        var ahead = name == "astro.eci_to_ecef"
        var text = String("G*z")
        if k == 0:
            text = String("G*(x*cos(era)+y*sin(era))") if ahead else String("G*(x*cos(era)-y*sin(era))")
        elif k == 1:
            text = String("G*(y*cos(era)-x*sin(era))") if ahead else String("G*(y*cos(era)+x*sin(era))")
        _give_formula(call, r, text, names, values, scale)
        return True
    if name == "astro.haversine_distance":
        # 2 R asin(sqrt(h)): d = R dh / sqrt(h (1 - h))
        var radius = Float32(call.real("radius", 6371008.8))
        var answer = r.guard.line(r.n)
        var far = r.guard.compare(RULE_GE, answer, r.guard.number(answer, radius * Float32(3.1415)))
        r.refuse_if(r.guard.add(r.bad_answer(True), far),
                    String("two points coincide or are antipodes, where the distance has no derivative"))
        var h = String("P=sin(0.5*(lat2-lat1));Q=sin(0.5*(lon2-lon1));")
        var form = String("P*P+cos(lat1)*cos(lat2)*Q*Q")
        var by = List[String]()
        for j in range(4):  # small-loop(the four angles)
            by.append(names[j].copy())
        var slopes = _formula(r.backward, h + form, names, values, by)
        # 1 - h from its own small terms (core/haversine_cell.mojo's antipodal form): near opposite points h rounds to 1
        var rest = String("S=sin(0.5*(lat1+lat2));C=cos(0.5*(lon2-lon1));J=S*S+cos(lat1)*cos(lat2)*C*C;")
        var root = _formula(r.backward, h + rest + "H=" + form + ";G/sqrt(H*J)", names, values, List[String]())[0]
        for j in range(4):  # small-loop(as above)
            _give_items(call, r, call.array_inputs[j], r.backward.scale(r.backward.mul(slopes[j], root), radius * scale))
        return True
    # the ellipsoid's semi-major axis, e^2 and 1 - e^2: WGS-84's, or of the two axes the frames' `ell` gives
    var major = String("6378137")
    var square = String("0.0066943799901413165")
    var rest = String("0.9933056200098587")
    var given = call.at("ell")
    if given >= 0:
        ref axes = call.values[given].numbers
        if len(axes) != 2:
            return False
        var flat = (axes[0] - axes[1]) / axes[0]
        var e2 = flat * (2.0 - flat)
        major = String("Ea")
        square = String("Eq")
        rest = String("Er")
        names.append(major.copy())
        values.append(r.backward.full([1], Float32(axes[0])))
        names.append(square.copy())
        values.append(r.backward.full([1], Float32(e2)))
        names.append(rest.copy())
        values.append(r.backward.full([1], Float32(1.0 - e2)))
    var ellipsoid = String("W=sqrt(1-") + square + "*s*s);N=" + major + "/W;M=N*" + rest + "/(W*W);"
    if name == "astro.vincenty_inverse":
        # the first variation of a geodesic's length: each end moves along or against the line
        r.refuse_answer(True, String("two points coincide, or the method did not converge, where the distance has no derivative"))
        for e in range(2):  # small-loop(the two ends)
            var here = names.copy()
            var words = values.copy()
            here.append(String("z"))
            words.append(r.backward.scale(azimuths[e], scale))
            var end = String("1") if e == 0 else String("2")
            var sign = String("-1") if e == 0 else String("1")
            var text = String("s=sin(lat") + end + ");" + ellipsoid + sign + "*G*M*cos(z)&" + sign + "*G*N*cos(lat" + end
            text += ")*sin(z)"
            var made = _formula(r.backward, text, here, words, List[String]())
            _give_items(call, r, call.array(String("lat") + end), r.backward.scale(made[0], scale))
            _give_items(call, r, call.array(String("lon") + end), r.backward.scale(made[1], scale))
        return True
    # the local frames' axes: e = (-sl, cl, 0), n = (-sp cl, -sp sl, cp), u = (cp cl, cp sl, sp)
    var from_local = name.startswith("astro.enu2") or name.startswith("astro.ned2")
    var to_local = name.endswith("2enu") or name.endswith("2ned")
    var weights: List[String] = [String("0"), String("0"), String("0")]  # of the ECEF words x, y, z in the answer
    if to_geodetic:
        r.refuse_answer(False, String("the point has no geodetic coordinates"))
        var angles: List[String] = [String("La"), String("Lo"), String("Lh")]
        for o in range(3):  # small-loop(the point's own coordinates)
            names.append(angles[o].copy())
            values.append(r.backward.scale(others[o], scale if o < 2 else Float32(1)))
        var latitude = r.guard.line(r.n if k == 0 else r.guard.output(r.n, 0, out_dims))
        latitude = r.guard.abs(r.guard.scale(latitude, scale))
        var pole = r.guard.compare(RULE_GE, latitude, r.guard.number(latitude, Float32(1.5707961)))
        r.refuse_if(r.guard.add(pole, r.bad_answer(False)),
                    String("the point is on the Earth's axis, where longitude and latitude have no derivative"))
        var out_scale = _RAD if degrees and k < 2 else Float32(1)
        var text = String("s=sin(La);c=cos(La);p=sin(Lo);q=cos(Lo);") + ellipsoid
        if k == 0:
            text += "F=G/(M+Lh);-F*s*q&-F*s*p&F*c"
        elif k == 1:
            text += "F=G/((N+Lh)*c);-F*p&F*q&0*F"
        else:
            text += "G*c*q&G*c*p&G*s"
        var step = _formula(r.backward, text, names, values, List[String]())
        var words: List[String] = [String("Gx"), String("Gy"), String("Gz")]
        for d in range(3):  # small-loop(the ECEF words)
            names.append(words[d].copy())
            values.append(r.backward.scale(step[d], out_scale))
            weights[d] = words[d].copy()
        if not from_local:
            var ecef: List[String] = [String("x"), String("y"), String("z")]
            for d in range(3):  # small-loop(as above)
                _give_items(call, r, call.array(ecef[d]), values[len(values) - 3 + d])
            return True
    elif from_local or name == "astro.geodetic2ecef":
        weights[k] = String("G")
    var ned = name.find("ned") >= 0
    var origin = String("")
    if from_local or to_local:
        origin = String("sp=sin(lat0);cp=cos(lat0);sl=sin(lon0);cl=cos(lon0);n0=") + major + "/sqrt(1-" + square + "*sp*sp);"
        origin += String("x0=(n0+h0)*cp*cl;y0=(n0+h0)*cp*sl;z0=(n0*") + rest + "+h0)*sp;"
    var text = String("")
    if from_local:
        # (enu2ecef names its offsets e1, n1, u1; every ned2 function n, e, d)
        var up = String("-1*d") if ned else (String("u1") if _entry(call, String("u1")) >= 0 else String("u"))
        var east = String("e1") if _entry(call, String("e1")) >= 0 else String("e")
        var north = String("n1") if _entry(call, String("n1")) >= 0 else String("n")
        text = origin + "U=" + up + ";T=cp*U-sp*" + north + ";"
        text += weights[0] + "*(x0+cl*T-sl*" + east + ")+" + weights[1] + "*(y0+sl*T+cl*" + east + ")+" + weights[2]
        text += "*(z0+sp*U+cp*" + north + ")"
    else:
        var point = String("X=x;Y=y;Z=z;")
        if name.startswith("astro.geodetic2"):
            var height = String("alt") if _entry(call, String("alt")) >= 0 else String("h")
            point = String("s=sin(lat);c=cos(lat);N=") + major + "/sqrt(1-" + square + "*s*s);X=(N+" + height
            point += ")*c*cos(lon);Y=(N+" + height + ")*c*sin(lon);Z=(N*" + rest + "+" + height + ")*s;"
        if not to_local:
            text = point + weights[0] + "*X+" + weights[1] + "*Y+" + weights[2] + "*Z"
        else:
            text = point + origin + "I=X-x0;J=Y-y0;K=Z-z0;T=cl*I+sl*J;"
            var which = k
            if ned:
                which = 1 - k if k < 2 else 2
            if which == 0:
                text += "G*(cl*J-sl*I)"
            elif which == 1:
                text += "G*(cp*K-sp*T)"
            else:
                text += String("-1" if ned else "1") + "*G*(sp*K+cp*T)"
    _give_formula(call, r, text, names, values, scale)
    return True


# ================================================================================================ ndimage: past the ends
def _elements(mut p: RuleProgram, places: Int, n: Int, mode: String) raises -> Int:
    """Which element of a line of n each whole-number place reads, -1 for none ('constant', 'grid-constant'):
    ndimage.map_coordinates of order 0 over 0, 1, 2, .., the library's own boundaries. `places`: any shape."""
    var shape = p.dims(places)
    var count = p.shapes[places].count()
    var found = p.call(String("ndimage.map_coordinates"), [_counting(p, n), p.reshape(places, [1, count])],
                       String("\"input\": {\"@input\": 0}, \"coordinates\": {\"@input\": 1}, \"order\": 0, \"cval\": -1.0, ")
                       + "\"mode\": \"" + mode + "\"", [count])
    return p.reshape(found, shape)


def _read_from(mut p: RuleProgram, n: Int, before: Int, after: Int, mode: String) raises -> Int:
    """The elements that the `before` places before a line of n and the `after` ones behind it read."""
    var sides = List[Int]()
    if before > 0:
        var left = _counting(p, before)
        sides.append(p.sub(left, p.number(left, Float32(before))))
    if after > 0:
        var right = _counting(p, after)
        sides.append(p.add(right, p.number(right, Float32(n))))
    return _elements(p, p.join(sides, 0), n, mode)


def _fold(mut p: RuleProgram, v: Int, axis: Int, n: Int, before: Int, mode: String) raises -> Int:
    """The adjoint of the extension: v, of `before` + n + .. places along `axis`, with every place outside added to the
    element it was read from."""
    var total = p.narrow(v, axis, before, n)
    var after = p.dim(v, axis) - before - n
    if mode == "constant" or before + after == 0:
        return total
    var lines = _axis_front(p, v, axis)
    var sides = List[Int]()
    if before > 0:
        sides.append(p.narrow(lines, 0, 0, before))
    if after > 0:
        sides.append(p.narrow(lines, 0, before + n, after))
    var added = _add_at(p, [n, p.dim(lines, 1)], [_read_from(p, n, before, after, mode)], [before + after],
                        p.join(sides, 0))
    return p.add(total, _axis_home(p, added, p.dims(total), axis))


def _extend(mut p: RuleProgram, x: Int, axis: Int, before: Int, after: Int, mode: String, cval: Float32) raises -> Int:
    """x with `before` and `after` more places along `axis`, as the filter reads them."""
    if before == 0 and after == 0:
        return x
    var n = p.dim(x, axis)
    var lines = _axis_front(p, x, axis)
    var rest = p.dim(lines, 1)
    var outside: Int
    if mode == "constant":
        outside = p.full([before + after, rest], cval)
    else:
        outside = _index(p, lines, [_read_from(p, n, before, after, mode)], [before + after])
    var parts = List[Int]()
    if before > 0:
        parts.append(p.narrow(outside, 0, 0, before))
    parts.append(lines)
    if after > 0:
        parts.append(p.narrow(outside, 0, before, after))
    var dims = p.dims(x)
    dims[axis] = before + n + after
    return _axis_home(p, p.join(parts, 0), dims, axis)


def _filter_mode(word: String) -> String:
    """What a filter's boundary mode is called where a place is read (ndimage.map_coordinates): a filter's 'wrap' has the
    period n, its 'grid-constant' is 'constant'; empty for a word the filters do not take."""
    if word == "wrap" or word == "grid-wrap":
        return String("grid-wrap")
    if word == "constant" or word == "grid-constant":
        return String("constant")
    if word == "reflect" or word == "grid-mirror":
        return String("reflect")
    return word.copy() if word == "nearest" or word == "mirror" else String("")


def _axes_given(call: RuleCall, rank: Int) -> List[Int]:
    """The filtered axes, from 0: `axes`, every one when it is not given."""
    var axes = call.whole_list("axes")
    if len(axes) == 0:
        for k in range(rank):  # small-loop(the axes)
            axes.append(k)
    for k in range(len(axes)):  # small-loop(the axes)
        if axes[k] < 0:
            axes[k] += rank
    return axes^


def _reals(call: RuleCall, name: String, count: Int, default: Float64) -> List[Float64]:
    """A number, or one an axis."""
    var k = call.at(name)
    if k >= 0 and len(call.values[k].numbers) == count:
        return call.values[k].numbers.copy()
    return List[Float64](length=count, fill=call.real(name, default))


def _reach(call: RuleCall, rank: Int, mut pads: List[Int], mut modes: List[String]) raises -> Bool:
    """By axis, how far the filter reads past an end (0: the axis is not filtered) and its extension. False: a form that is
    not read."""
    var name = call.name.copy()
    pads = List[Int](length=rank, fill=0)
    var at = call.at("mode")
    var words = List[String]()
    if at >= 0 and len(call.values[at].texts) > 0:
        if name != "ndimage.gaussian_filter" and name != "ndimage.uniform_filter":
            return False
        for k in range(len(call.values[at].texts)):  # small-loop(one mode an axis)
            words.append(_filter_mode(call.values[at].texts[k]))
    else:
        words.append(_filter_mode(call.text("mode", String("reflect"))))
    modes = List[String](length=rank, fill=String("constant"))
    var one_axis = name.endswith("1d")
    var axes = List[Int]()
    if one_axis:
        var axis = call.whole("axis", -1)
        axes.append(axis + rank if axis < 0 else axis)
    elif name == "ndimage.sobel" or name == "ndimage.prewitt":
        for k in range(rank):  # small-loop(the axes)
            axes.append(k)
    else:
        axes = _axes_given(call, rank)
    var count = len(axes)
    if len(words) != 1 and len(words) != count:
        return False
    var gauss = name.find("gaussian") >= 0
    var sigmas = _reals(call, String("sigma"), count, 1.0)
    var radii = _reals(call, String("radius"), count, -1.0)
    var sizes = _reals(call, String("size"), count, 3.0)
    var weights = call.array("weights")
    for k in range(count):  # small-loop(the filtered axes)
        if axes[k] < 0 or axes[k] >= rank:
            return False
        var reach = 1  # laplace, sobel, prewitt
        if gauss:
            reach = Int(radii[k]) if radii[k] >= 0.0 else Int(call.real("truncate", 4.0) * sigmas[k] + 0.5) + 1
        elif name.startswith("ndimage.uniform"):
            reach = Int(sizes[k])
        elif weights >= 0:
            var d = 0 if one_axis else k
            if d >= call.in_shapes[weights].ndim:
                return False
            reach = call.in_shapes[weights].d[d]
        pads[axes[k]] = max(reach, 1)
        var word = words[k].copy() if len(words) > 1 else words[0].copy()
        if word.byte_length() == 0 or call.in_shapes[call.array("input")].d[axes[k]] > _MOST_PLACES:
            return False
        modes[axes[k]] = word^
    return True


def _filter_back(mut p: RuleProgram, name: String, settings: String, arrays: String, more: List[Int], g: Int,
                 pads: List[Int], modes: List[String], dims: List[Int]) raises -> Int:
    """L^T g for the linear filter `name` (the module's A FILTER): the filter over g with zeros around it, every filtered
    axis read backwards before and after, then the extension's adjoint. `arrays`, `more`: its arrays after the input."""
    var v = g
    var axes = List[Int]()
    for d in range(len(pads)):  # small-loop(the axes)
        if pads[d] > 0:
            v = p.pad(v, d, pads[d], pads[d])
            axes.append(d)
    v = p.flip(v, axes)
    var args: List[Int] = [v]
    for k in range(len(more)):  # small-loop(the weights)
        args.append(more[k])
    var shape = p.dims(v)
    v = p.call(name, args, String("\"input\": {\"@input\": 0}") + arrays + settings
               + ", \"mode\": \"constant\", \"cval\": 0.0", shape)
    v = p.flip(v, axes)
    for d in range(len(pads)):  # small-loop(the axes)
        if pads[d] > 0:
            v = _fold(p, v, d, dims[d], pads[d], modes[d])
    return v


def _filter(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var ii = call.array("input")
    var iw = call.array("weights")
    if ii < 0:
        return False
    var rank = call.in_shapes[ii].ndim
    var pads = List[Int]()
    var modes = List[String]()
    if rank < 1 or not _reach(call, rank, pads, modes):
        return False
    if r.wants(iw) and call.named("axes") and call.at("axes") >= 0:
        return False
    if r.wants(iw):  # (the input's own gradient reads no number of the input)
        r.refuse_answer(False, String("the answer is not finite, where the weights' gradient is not either"))
    var dims = call.in_shapes[ii].dims()
    var w = r.keep_input(iw) if iw >= 0 and r.wants(ii) else -1
    var x = r.keep_input(ii) if r.wants(iw) else -1
    var g = r.gradient()
    if r.wants(ii):
        var more = List[Int]()
        if w >= 0:
            more.append(w)
        var settings = _settings(call, [String("mode"), String("cval")])
        r.give(ii, _filter_back(r.backward, call.name, settings,
                                String(", \"weights\": {\"@input\": 1}") if w >= 0 else String(""), more, g, pads, modes, dims))
    if not r.wants(iw):
        return True
    # the weights: d L / d w[k] = sum over t of g[t] x[t - lead + k], x extended: the correlation of x with g where they
    # overlap whole. A convolution is the correlation with its weights backwards and its origin mirrored
    ref p = r.backward
    x = p.values(x, call.in_ids[ii])
    var sizes = call.in_shapes[iw].dims()
    var convolve = call.name.find("convolve") >= 0
    var cval = Float32(call.real("cval", 0.0))
    var axes = List[Int]()
    if call.name.endswith("1d"):
        var axis = call.whole("axis", -1)
        axes.append(axis + rank if axis < 0 else axis)
    else:
        axes = _axes_given(call, rank)
    var origins = _reals(call, String("origin"), len(axes), 0.0)
    for k in range(len(axes)):  # small-loop(the filtered axes)
        var origin = Int(origins[k])
        if convolve:
            origin = -origin - (1 if sizes[k] % 2 == 0 else 0)
        var lead = sizes[k] // 2 + origin
        x = _extend(p, x, axes[k], lead, sizes[k] - 1 - lead, modes[axes[k]], cval)
    if len(axes) == 1:  # one axis: every line a channel
        x = _to_last(p, x, axes[0])
        g = _to_last(p, g, axes[0])
        var n = dims[axes[0]]
        var lines = p.shapes[g].count() // n
        var sums = p.conv2d(p.reshape(x, [1, lines, 1, n + sizes[0] - 1]), p.reshape(g, [1, lines, 1, n]))
        var dw = p.reshape(sums, [sizes[0]])
        r.give(iw, p.flip(dw, [0]) if convolve else dw)
        return True
    # the last two axes by one two-dimensional correlation, the axes before them as channels, one correlation for each of
    # the weights' places along those
    var lead_places = _count(sizes, 0, rank - 2)
    var channels = _count(dims, 0, rank - 2)
    var image = p.reshape(g, [1, channels, dims[rank - 2], dims[rank - 1]])
    var parts = List[Int]()
    for place in range(lead_places):  # small-loop(the weights' places along the axes before the last two)
        var slab = x
        var rest = place
        for back in range(rank - 2):  # small-loop(the axes before the last two)
            var d = rank - 3 - back
            slab = p.narrow(slab, d, rest % sizes[d], dims[d])
            rest //= sizes[d]
        var wide = p.reshape(slab, [1, channels, p.dim(x, rank - 2), p.dim(x, rank - 1)])
        parts.append(p.conv2d(wide, image))
    var dw = p.reshape(p.join(parts, 0), sizes)
    var all = List[Int]()
    for d in range(rank):  # small-loop(the axes)
        all.append(d)
    r.give(iw, p.flip(dw, all) if convolve else dw)
    return True


def _magnitude(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """y = sqrt(sum_k (F_k x)^2), F_k the derivative filter along axis k: the gradient is sum_k F_k^T (g F_k x / y)."""
    if len(call.array_keys) != 1:
        return False
    var rank = call.in_shapes[0].ndim
    var pads = List[Int]()
    var modes = List[String]()
    if rank < 1 or not _reach(call, rank, pads, modes):
        return False
    var gauss = call.name == "ndimage.gaussian_gradient_magnitude"
    var filter = String("ndimage.gaussian_filter") if gauss else String("ndimage.") + call.text("derivative", String("sobel"))
    if not gauss:  # (sobel and prewitt smooth along every other axis)
        for d in range(rank):  # small-loop(the axes)
            pads[d] = 1
            modes[d] = _filter_mode(call.text("mode", String("reflect")))
    r.refuse_answer(True, String("the gradient magnitude is 0 somewhere, where it has no derivative"))
    var x = r.keep_input(0)
    var y = r.keep_answer()
    var g = r.backward.div(r.gradient(), y)
    var dims = call.in_shapes[0].dims()
    var axes = _axes_given(call, rank)
    var edge = String(", \"mode\": \"") + call.text("mode", String("reflect")) + "\", \"cval\": " + String(call.real("cval", 0.0))
    for k in range(len(axes)):  # small-loop(the filtered axes)
        var settings = String(", \"axis\": ") + String(axes[k])
        if gauss:
            settings = _settings(call, [String("mode"), String("cval")]) + ", \"order\": ["
            for j in range(len(axes)):  # small-loop(as above)
                settings += (String(", ") if j > 0 else String("")) + ("1" if j == k else "0")
            settings += "]"
        var part = r.backward.call(filter, [x], String("\"input\": {\"@input\": 0}") + settings + edge, dims)
        var pulled = r.backward.mul(g, part)
        r.give(0, _filter_back(r.backward, filter, settings, String(""), List[Int](), pulled, pads, modes, dims))
    return True


# ================================================================================================ ndimage: splines
def _whole_sample(mode: String) -> Bool:
    """The prefilter of this mode extends its line whole-sample symmetric (image/resample_body.mojo)."""
    return mode == "mirror" or mode == "constant" or mode == "grid-constant" or mode == "wrap"


def _prefilter(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    if len(call.array_keys) != 1:
        return False
    var mode = call.text("mode", String("mirror"))
    var rank = call.in_shapes[0].ndim
    if rank < 1:
        return False
    var g = r.gradient()
    if call.whole("order", 3) < 2:
        r.give(0, g)
        return True
    var axes = List[Int]()
    if call.name.endswith("1d"):
        var axis = call.whole("axis", -1)
        axes.append(axis + rank if axis < 0 else axis)
    else:
        for d in range(rank):  # small-loop(the axes)
            axes.append(d)
    var dims = call.in_shapes[0].dims()
    if _whole_sample(mode):
        for k in range(len(axes)):  # small-loop(the axes)
            g = r.backward.ends(g, axes[k], Float32(2), Float32(1), Float32(2))
    g = r.backward.call(call.name, [g], String("\"input\": {\"@input\": 0}") + _settings(call, List[String]()), dims)
    if _whole_sample(mode):
        for k in range(len(axes)):  # small-loop(as above)
            g = r.backward.ends(g, axes[k], Float32(0.5), Float32(1), Float32(0.5))
    r.give(0, g)
    return True


def _spline_values(mut p: RuleProgram, v: Int, axis: Int, order: Int, mode: String) raises -> Int:
    """The coefficients of v's lines along `axis`: ndimage.spline_filter1d with the boundary the prefilter of `mode` has."""
    var dims = p.dims(v)
    return p.call(String("ndimage.spline_filter1d"), [v], String("\"input\": {\"@input\": 0}, \"order\": ") + String(order)
                  + ", \"axis\": " + String(axis) + ", \"mode\": \""
                  + ("mirror" if _whole_sample(mode) else ("grid-wrap" if mode == "grid-wrap" else "reflect")) + "\"", dims)


def _spline_pad(order: Int, mode: String, pre: Bool) -> Int:
    return _SPLINE_PAD if order >= 2 and pre and (mode == "nearest" or mode == "grid-constant") else 0


def _coefficients(mut p: RuleProgram, x: Int, axis: Int, order: Int, mode: String, pre: Bool, cval: Float32) raises -> Int:
    """What the taps along `axis` read: x's lines, extended and prefiltered as the function does it."""
    if order < 2 or not pre:
        return x
    var pad = _spline_pad(order, mode, pre)
    var wide = _extend(p, x, axis, pad, pad, String("nearest") if mode == "nearest" else String("constant"), cval)
    return _spline_values(p, wide, axis, order, mode)


def _coefficients_back(mut p: RuleProgram, g: Int, axis: Int, n: Int, order: Int, mode: String, pre: Bool) raises -> Int:
    """The adjoint of `_coefficients`: `axis` has n elements again."""
    if order < 2 or not pre:
        return g
    var v = g
    if _whole_sample(mode):
        v = p.ends(v, axis, Float32(2), Float32(1), Float32(2))
    v = _spline_values(p, v, axis, order, mode)
    if _whole_sample(mode):
        v = p.ends(v, axis, Float32(0.5), Float32(1), Float32(0.5))
    return _fold(p, v, axis, n, _spline_pad(order, mode, pre), String("nearest") if mode == "nearest" else String("constant"))


def _taps_at(mut p: RuleProgram, v: Int, order: Int, q: Int) raises -> Int:
    """(m, q): the B-spline of degree `order` about each of q neighbouring places 0 .. q - 1 at the m places v among them:
    the library's interpolation over lines that hold one 1 (q of them behind one another, a 0 on each side of each)."""
    var m = p.dim(v, 0)
    var lines = p.reshape(p.pad(_eye(p, q), 1, 1, 1), [q * (q + 2)])
    var starts = p.scale(p.reshape(_counting(p, q), [1, q]), Float32(q + 2))
    var places = p.add(p.add(p.reshape(v, [m, 1]), p.full([1, 1], Float32(1))), starts)
    var made = p.call(String("ndimage.map_coordinates"), [lines, p.reshape(places, [1, m * q])],
                      String("\"input\": {\"@input\": 0}, \"coordinates\": {\"@input\": 1}, \"order\": ") + String(order)
                      + ", \"mode\": \"mirror\", \"prefilter\": false", [m * q])
    return p.reshape(made, [m, q])


def _taps(mut p: RuleProgram, u: Int, n: Int, order: Int, mode: String, pre: Bool, slopes: Bool, mut at: List[Int],
          mut weight: List[Int], mut slope: List[Int]) raises:
    """What the function reads of one axis of n elements at the m places u (image/resample_body.mojo `img_gather_point`):
    onto the lists (m, order + 1) coefficients' places in `_coefficients`' line, their weights and, asked for, the weights'
    derivatives in u. A place outside a 'constant' line has weights of 0, as a tap that reads cval has. The derivative of a
    spline's weight of degree p is that of degree p - 1 half a step on, less that half a step back. A place on a sample with
    order 1 has the slope to its right, the last one of a 'constant' line that to its left."""
    var m = p.dim(u, 0)
    var q = order + 1
    var pad = _spline_pad(order, mode, pre)
    var held = n + 2 * pad
    var place = u
    var inside = -1
    if mode == "constant":
        inside = p.mul(p.compare(RULE_GE, u, p.number(u, Float32(0))), p.compare(RULE_LE, u, p.number(u, Float32(n - 1))))
        place = p.mul(u, inside)
    elif mode == "wrap":  # (its places come back by n - 1, its taps are mirrored: the place is what order 1 reads of a ramp)
        place = p.call(String("ndimage.map_coordinates"), [_counting(p, n), p.reshape(u, [1, m])],
                       String("\"input\": {\"@input\": 0}, \"coordinates\": {\"@input\": 1}, \"order\": 1, \"mode\": \"wrap\""),
                       [m])
    elif mode == "nearest" or mode == "grid-constant":
        place = p.add(place, p.number(place, Float32(pad)))
        place = p._binary(_OP_MAXIMUM, place, p.number(place, Float32(-order - 1)))
        place = p._binary(_OP_MINIMUM, place, p.number(place, Float32(held + order + 1)))
    var lead = order // 2
    var whole = p._unary(_OP_FLOOR, place if order % 2 == 1 else p.add(place, p.number(place, Float32(0.5))))
    if order == 1 and n > 1 and (mode == "constant" or mode == "wrap"):
        whole = p._binary(_OP_MINIMUM, whole, p.number(whole, Float32(n - 2)))
    var steps = p.sub(_counting(p, q), p.full([q], Float32(lead)))
    var asked = p.add(p.reshape(whole, [m, 1]), p.reshape(steps, [1, q]))
    var found = _elements(p, asked, held, String("mirror") if mode == "constant" or mode == "wrap" else mode)
    var counts = -1  # (0 for a tap that reads no coefficient)
    if mode == "grid-constant":
        counts = p.compare(RULE_GE, found, p.number(found, Float32(0)))
        found = p.mul(found, counts)
    if inside >= 0:
        counts = p.reshape(inside, [m, 1])
    var v = p.add(p.sub(place, whole), p.number(place, Float32(lead)))
    var made = p.full([m, 1], Float32(1)) if order == 0 else _taps_at(p, v, order, q)
    at.append(found)
    weight.append(made if counts < 0 else p.mul(made, counts))
    if not slopes:
        return
    var turned: Int
    if order == 0 or n < 2:
        turned = p.full([m, q], Float32(0))
    elif order == 1:
        var signs = p.sub(p.scale(_counting(p, 2), Float32(2)), p.full([2], Float32(1)))  # (-1, 1)
        turned = _spread(p, p.reshape(signs, [1, 2]), [m, 2])
    else:
        var half = p.number(v, Float32(0.5))
        turned = p.sub(_taps_at(p, p.add(v, half), order - 1, q), _taps_at(p, p.sub(v, half), order - 1, q))
    slope.append(turned if counts < 0 else p.mul(turned, counts))


def _together(mut p: RuleProgram, weights: List[Int], m: Int) raises -> Int:
    """(m, q0 q1 ..): the products of the axes' weights, the last axis fastest."""
    var made = weights[0]
    for d in range(1, len(weights)):  # small-loop(the axes)
        var left = p.dim(made, 1)
        var right = p.dim(weights[d], 1)
        made = p.reshape(p.mul(p.reshape(made, [m, left, 1]), p.reshape(weights[d], [m, 1, right])), [m, left * right])
    return made


def _broadcast_places(mut p: RuleProgram, at: List[Int], m: Int, mut shape: List[Int]) raises -> List[Int]:
    """The axes' places (m, q_d), each with an axis of its own behind the m; `shape` what they broadcast to."""
    shape = List[Int](length=1, fill=m)
    for d in range(len(at)):  # small-loop(the axes)
        shape.append(p.dim(at[d], 1))
    var made = List[Int]()
    for d in range(len(at)):  # small-loop(the axes)
        var own = List[Int](length=len(at) + 1, fill=1)
        own[0] = m
        own[d + 1] = p.dim(at[d], 1)
        made.append(p.reshape(at[d], own))
    return made^


def _product_back(mut p: RuleProgram, held: List[Int], at: List[Int], weights: Int, g: Int, m: Int) raises -> Int:
    """(held.., curves): the gradient of the values whose products of `weights` (m, q0 q1 ..) make the answers, g (m, curves)."""
    var curves = p.dim(g, 1)
    var shape = List[Int]()
    var places = _broadcast_places(p, at, m, shape)
    var rows = p.mul(p.reshape(weights, [m, p.dim(weights, 1), 1]), p.reshape(g, [m, 1, curves]))
    var wide = shape.copy()
    wide.append(curves)
    var dims = held.copy()
    dims.append(curves)
    return _add_at(p, dims, places, shape, p.reshape(rows, wide))


def _move(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var name = call.name.copy()
    var ii = call.array("input")
    if ii < 0:
        return False
    var dims = call.in_shapes[ii].dims()
    var rank = len(dims)
    var order = call.whole("order", 3)
    var mode = call.text("mode", String("constant"))
    if mode == "grid-mirror":
        mode = String("reflect")
    var pre = call.truth("prefilter", True)
    var out_dims = call.out_shape.dims()
    if rank < 1 or rank > 5 or order < 0 or order > 5:
        return False
    for d in range(rank):  # small-loop(the axes)
        if dims[d] + 2 * _SPLINE_PAD > _MOST_PLACES or (d < len(out_dims) and out_dims[d] > _MOST_PLACES
                                                        and name != "ndimage.map_coordinates"):
            return False
    var m = call.out_shape.count()
    if name == "ndimage.zoom" or name == "ndimage.shift":
        # a product of one map an axis, taken one axis after another
        if len(call.array_keys) != 1 or len(out_dims) != rank:
            return False
        var moves = _reals(call, String("shift"), rank, 0.0)
        var v = r.gradient()
        for d in range(rank):  # small-loop(the axes)
            var n = dims[d]
            var made = out_dims[d]
            var u = _counting(r.backward, made)
            if name == "ndimage.shift":
                u = r.backward.add(u, r.backward.number(u, Float32(-moves[d])))
            elif made == n and (order < 2 or pre) and mode != "wrap":
                continue  # (an axis that keeps its length is not read: image/image_plan.mojo img_identity_ok)
            elif call.truth("grid_mode", False):
                u = r.backward.add(u, r.backward.number(u, Float32(0.5)))
                u = r.backward.scale(u, Float32(Float64(n) / Float64(made)))
                u = r.backward.sub(u, r.backward.number(u, Float32(0.5)))
            elif made > 1:
                u = r.backward.scale(u, Float32(Float64(n - 1) / Float64(made - 1)))
            var at = List[Int]()
            var weight = List[Int]()
            var slope = List[Int]()
            _taps(r.backward, u, n, order, mode, pre, False, at, weight, slope)
            var own = r.backward.dims(v)
            own[d] = n
            var held: List[Int] = [n + 2 * _spline_pad(order, mode, pre)]
            var lines = _product_back(r.backward, held, at, weight[0], _axis_front(r.backward, v, d), made)
            v = _axis_home(r.backward, _coefficients_back(r.backward, lines, 0, n, order, mode, pre), own, d)
        r.give(ii, v)
        return True
    if name == "ndimage.rotate":
        return _rotated(call, r, dims, order, mode, pre)
    var ip = call.array("coordinates") if name == "ndimage.map_coordinates" else call.array("matrix")
    if ip < 0:
        return False
    r.refuse_answer(False, String("a place is not finite, or the answer is not"))
    var places = r.keep_input(ip)
    var x = r.keep_input(ii) if r.wants(ip) else -1
    var g = r.gradient()
    ref p = r.backward
    places = p.values(places, call.in_ids[ip])
    if x >= 0:
        x = p.values(x, call.in_ids[ii])
    g = p.reshape(g, [m])
    var grid = -1
    var own = p.dims(places)
    if name == "ndimage.map_coordinates":
        places = p.reshape(places, [rank, m])
    else:
        # the places are the matrix times the answer's own indices, plus the offset
        if len(out_dims) != rank:
            return False
        var lines = List[Int]()
        for d in range(rank):  # small-loop(the axes)
            var along = List[Int](length=rank, fill=1)
            along[d] = out_dims[d]
            var index = _spread(p, p.reshape(_counting(p, out_dims[d]), along), out_dims)
            lines.append(p.reshape(index, [1, m]))
        grid = p.join(lines, 0)
        var offsets = _reals(call, String("offset"), rank, 0.0)
        var shift = -1
        if len(own) == 1:
            places = p.mul(p.reshape(places, [rank, 1]), grid)
        else:
            var square = p.narrow(p.narrow(places, 0, 0, rank), 1, 0, rank)
            if own[1] == rank + 1:
                shift = p.narrow(p.narrow(places, 0, 0, rank), 1, rank, 1)
            places = p.matmul(square, grid)
        if shift < 0:
            var each = List[Int]()
            for d in range(rank):  # small-loop(the axes)
                each.append(p.full([1, 1], Float32(offsets[d])))
            shift = p.join(each, 0)
        places = p.add(places, shift)
    var at = List[Int]()
    var weights = List[Int]()
    var turned = List[Int]()
    var held = List[Int]()
    for d in range(rank):  # small-loop(the axes)
        _taps(p, p.reshape(p.narrow(places, 0, d, 1), [m]), dims[d], order, mode, pre, r.wants(ip), at, weights, turned)
        held.append(dims[d] + 2 * _spline_pad(order, mode, pre))
    if r.wants(ii):
        var v = _product_back(p, held, at, _together(p, weights, m), p.reshape(g, [m, 1]), m)
        v = p.reshape(v, held)
        for d in range(rank):  # small-loop(the axes)
            v = _coefficients_back(p, v, d, dims[d], order, mode, pre)
        r.give(ii, v)
    if not r.wants(ip):
        return True
    # the coefficients each answer reads, times the weights with one axis' derivative in its place
    var cval = Float32(call.real("cval", 0.0))
    for d in range(rank):  # small-loop(the axes)
        x = _coefficients(p, x, d, order, mode, pre, cval)
    var shape = List[Int]()
    var spots = _broadcast_places(p, at, m, shape)
    var taps = p.dim(weights[0], 1)
    var count = 1
    for _ in range(rank):  # small-loop(the axes)
        count *= taps
    var found = p.reshape(_index(p, x, spots, shape), [m, count])
    if mode == "grid-constant" and cval != Float32(0):
        # (a tap past the grid reads cval and all the weights add up to 1: the answer is cval plus the weights of the taps
        # inside times what they read less cval)
        found = p.sub(found, p.number(found, cval))
    var slopes = List[Int]()
    for d in range(rank):  # small-loop(the axes)
        var one = weights.copy()
        one[d] = turned[d]
        var moved = p.reshape(p.sum(p.mul(found, _together(p, one, m)), [1]), [m])
        slopes.append(p.reshape(p.mul(g, moved), [1, m]))
    var d_places = p.join(slopes, 0)
    if grid < 0:
        r.give(ip, p.reshape(d_places, own))
        return True
    if len(own) == 1:
        r.give(ip, p.reshape(p.sum(p.mul(d_places, grid), [1]), own))
        return True
    var d_matrix = p.matmul(d_places, p.transpose(grid))
    if own[1] == rank + 1:
        d_matrix = p.join([d_matrix, p.sum(d_places, [1])], 1)
    r.give(ip, p.pad(d_matrix, 0, 0, own[0] - rank))
    return True


def _rotated(call: RuleCall, mut r: RuleBuild, dims: List[Int], order: Int, mode: String, pre: Bool) raises -> Bool:
    """rotate: every plane of the two axes read at the matrix [[c, s], [-s, c]] about the planes' centres
    (image/ndi_move_entry.mojo `_rotation`). The other axes are a stack: the curves of one adjoint."""
    var rank = len(dims)
    if rank < 2 or len(call.array_keys) != 1:
        return False
    var plane = call.whole_list("axes")
    if len(plane) == 0:
        plane = [1, 0]
    if len(plane) != 2:
        return False
    var a = plane[0] + rank if plane[0] < 0 else plane[0]
    var b = plane[1] + rank if plane[1] < 0 else plane[1]
    var first = min(a, b)
    var second = max(a, b)
    var h = dims[first]
    var w = dims[second]
    var oh = call.out_shape.d[first]
    var ow = call.out_shape.d[second]
    var others = List[Int]()
    for d in range(rank):  # small-loop(the axes)
        if d != first and d != second:
            others.append(d)
    var g = r.gradient()
    ref p = r.backward
    var forward: List[Int] = [first, second]
    for k in range(len(others)):  # small-loop(the axes)
        forward.append(others[k])
    g = p.permute(g, forward)
    var m = oh * ow
    var stack = p.shapes[g].count() // m
    g = p.reshape(g, [m, stack])
    var angle = String("\"x\": {\"@array\": [") + String(call.real("angle", 0.0)) + "]}"
    var c = p.call(String("special.cosdg"), List[Int](), angle, [1])
    var s = p.call(String("special.sindg"), List[Int](), angle, [1])
    var row = p.reshape(p.sub(_counting(p, oh), p.full([oh], Float32(Float64(oh - 1) / 2.0))), [oh, 1])
    var column = p.reshape(p.sub(_counting(p, ow), p.full([ow], Float32(Float64(ow - 1) / 2.0))), [1, ow])
    var u = p.add(p.add(p.mul(row, c), p.mul(column, s)), p.full([1, 1], Float32(Float64(h - 1) / 2.0)))
    var v = p.add(p.sub(p.mul(column, c), p.mul(row, s)), p.full([1, 1], Float32(Float64(w - 1) / 2.0)))
    var at = List[Int]()
    var weights = List[Int]()
    var turned = List[Int]()
    _taps(p, p.reshape(u, [m]), h, order, mode, pre, False, at, weights, turned)
    _taps(p, p.reshape(v, [m]), w, order, mode, pre, False, at, weights, turned)
    var pad = _spline_pad(order, mode, pre)
    var made = _product_back(p, [h + 2 * pad, w + 2 * pad], at, _together(p, weights, m), g, m)
    made = _coefficients_back(p, made, 0, h, order, mode, pre)
    made = _coefficients_back(p, made, 1, w, order, mode, pre)
    var shape = List[Int]()
    for k in range(rank):  # small-loop(the axes)
        shape.append(dims[forward[k]])
    made = p.reshape(made, shape)
    var back = List[Int](length=rank, fill=0)
    for k in range(rank):  # small-loop(as above)
        back[forward[k]] = k
    r.give(0, p.permute(made, back))
    return True


# ================================================================================================ ndimage: spectra, labels
def _fourier(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """fourier_gaussian, _uniform, _ellipsoid, _shift: each element times a factor, the function's answer for ones. The
    gradient is the incoming one times the factor's conjugate."""
    if len(call.array_keys) != 1 or call.in_ids[0]:
        return False
    var whole = call.out_shape.dims()
    if call.complex:
        _ = whole.pop()
    var x_real = call.in_shapes[0].ndim == len(whole)
    var turns = call.name == "ndimage.fourier_shift"
    var g = r.gradient()
    ref p = r.backward
    var ones = p.full(whole, Float32(1))
    var dims = whole.copy()
    if turns:
        dims.append(2)
    var factor = p.call(call.name, [ones], String("\"input\": {\"@input\": 0}") + _settings(call, List[String]()), dims)
    if not call.complex:
        r.give(0, p.mul(g, factor))
        return True
    var last = len(whole)
    if not turns:
        dims.append(1)
        factor = p.reshape(factor, dims)
        g = p.mul(g, factor)
    else:
        # (a + i b)(c - i d) = (a c + b d) + i (b c - a d)
        var a = p.narrow(g, last, 0, 1)
        var b = p.narrow(g, last, 1, 1)
        var c = p.narrow(factor, last, 0, 1)
        var d = p.narrow(factor, last, 1, 1)
        g = p.join([p.add(p.mul(a, c), p.mul(b, d)), p.sub(p.mul(b, c), p.mul(a, d))], last)
    if x_real:
        g = p.reshape(p.narrow(g, last, 0, 1), whole)
    r.give(0, g)
    return True


def _own_places(mut p: RuleProgram, dims: List[Int]) raises -> Int:
    """(elements, axes): where each element of an array of extents `dims` stands."""
    var size = _count(dims, 0, len(dims))
    var columns = List[Int]()
    for d in range(len(dims)):  # small-loop(the axes)
        var along = List[Int](length=len(dims), fill=1)
        along[d] = dims[d]
        columns.append(p.reshape(_spread(p, p.reshape(_counting(p, dims[d]), along), dims), [size, 1]))
    return p.join(columns, 1)


def _by_label(call: RuleCall, mut p: RuleProgram, x: Int, l: Int, y: Int, g: Int, labels: List[Float64], top: Int,
              dims: List[Int]) raises -> Int:
    """`_measure` for many labels: what a label's elements share is made a label, laid into a line over the label values 0 ..
    `top` and one more, 0, for every other value, and read back at each element. No table of elements times labels. g and y
    (labels, 1)."""
    var groups = len(labels)
    var size = _count(dims, 0, len(dims))
    var one = p.full(dims, Float32(1))
    var values = _spread(p, x, dims) if x >= 0 else -1
    var given = String("\"input\": {\"@input\": 0}, \"labels\": {\"@input\": 1}") + _settings(call, List[String]())
    var shared = g
    var centre = -1
    var spread = call.name == "ndimage.variance" or call.name == "ndimage.standard_deviation"
    if call.name != "ndimage.sum_labels":
        shared = p.div(shared, p.reshape(p.call(String("ndimage.sum_labels"), [one, l], given, [groups]), [groups, 1]))
    if spread:
        centre = p.reshape(p.call(String("ndimage.mean"), [values, l], given, [groups]), [groups, 1])
        shared = p.div(shared, y) if call.name == "ndimage.standard_deviation" else p.scale(shared, Float32(2))
    var listed = String("\"input\": {\"@array\": [")
    for k in range(groups):  # small-loop(the labels asked for)
        listed += (String(", ") if k > 0 else String("")) + String(labels[k])
    # (a line of numbers of the call as a tensor: the prefilter of order 1 changes nothing)
    var asked = p.call(String("ndimage.spline_filter1d"), List[Int](), listed + "]}, \"order\": 1", [groups])
    var own = p.reshape(_spread(p, l, dims), [size])
    var fits = p.mul(p.compare(RULE_GE, own, p.number(own, Float32(0))), p.compare(RULE_LE, own, p.number(own, Float32(top))))
    fits = p.mul(fits, p.compare(RULE_EQ, own, p._unary(_OP_FLOOR, own)))
    own = p.pick(fits, own, p.number(own, Float32(top + 1)))
    var line: List[Int] = [top + 2, 1]
    # (a label asked for twice: its gradients add up, its centre is one number)
    var slope = _index(p, _add_at(p, line, [asked], [groups], shared), [own], [size])
    if centre >= 0:
        var laid = p.node(_OP_SCATTER_ND, [p.full(line, Float32(0)), p.reshape(asked, [groups, 1]), centre], [0],
                          List[Float32](), ShapeN.of(line))
        var at = p.reshape(values, [size, 1])
        slope = p.mul(slope, p.sub(at, _index(p, laid, [own], [size])))
    return p.reshape(p.sum(slope, [1]), dims)


def _measure(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """sum_labels, mean, variance, standard_deviation of the elements of each label (over their number): 1, 1 / N,
    2 (x - mean) / N and (x - mean) / (N std) for the elements of the label, 0 for the others; center_of_mass, sum(x i) /
    sum(x) along each axis: (i - centre) / sum(x)."""
    var ii = call.array("input")
    var il = call.array("labels")
    if ii < 0 or not _wants_only(call, r, [String("input")]):
        return False
    var index = call.at("index")
    var labels = List[Float64]()
    if index >= 0:
        labels = call.values[index].numbers.copy()
        if len(labels) == 0:
            labels.append(call.values[index].number)
        if call.values[index].cols != 0:
            return False
    var mass = call.name == "ndimage.center_of_mass"
    if mass and call.output > 0:
        # a sequence of labels is answered as a list, one centre a label: its part j is output j + 1 (autograd/
        # function_node.mojo THE NUMBERS) and depends on label j alone
        if call.output > len(labels):
            return False
        labels = [labels[call.output - 1]]
    var groups = max(len(labels), 1)
    var dims = call.in_shapes[ii].dims()
    if il >= 0:
        dims = rn_broadcast(call.in_shapes[ii], call.in_shapes[il]).dims()
    var size = _count(dims, 0, len(dims))
    var plain = call.name == "ndimage.sum_labels"
    var mean = call.name == "ndimage.mean"
    var root = call.name == "ndimage.standard_deviation"
    var wide = len(dims) if mass else 1
    if call.out_shape.count() != groups * wide:
        return False
    r.refuse_answer(root, String("a label has no element, or a deviation of 0, where it has no derivative") if root else
                    (String("a label has no element, or its elements add up to 0") if mass else
                     String("a label has no element")))
    var x = -1 if plain or mean else r.keep_input(ii)
    var l = r.keep_input(il) if il >= 0 else -1
    var y = r.keep_answer() if root or mass else -1
    var g = r.gradient()
    ref p = r.backward
    if x >= 0:
        x = p.values(x, call.in_ids[ii])
    if groups > 4 and il >= 0:
        var top = 0
        var whole = True
        for k in range(groups):  # small-loop(the labels asked for)
            whole = whole and labels[k] >= 0.0 and labels[k] <= Float64(_MOST_PLACES - 2)
            if whole:
                whole = Float64(Int(labels[k])) == labels[k]
                top = max(top, Int(labels[k]))
        if whole and top <= max(4 * size, 65536):
            var made = _by_label(call, p, x, p.values(l, call.in_ids[il]), p.reshape(y, [groups, wide]) if y >= 0 else -1,
                                 p.reshape(g, [groups, wide]), labels, top, dims)
            r.give(ii, made)
            return True
    if not mass:
        g = p.reshape(g, [1, groups])
    var member = p.full([size, 1], Float32(1))
    if l >= 0:
        l = p.reshape(_spread(p, p.values(l, call.in_ids[il]), dims), [size, 1])
        if len(labels) == 0:  # (no index: every label above 0 is one group)
            member = p.compare(RULE_GT, l, p.number(l, Float32(0)))
        else:
            var each = List[Int]()
            for k in range(groups):  # small-loop(the labels asked for)
                each.append(p.full([1, 1], Float32(labels[k])))
            member = p.compare(RULE_EQ, l, p.join(each, 1))
    var slope = member
    if mass:
        # (elements, labels): sum over the axes of g (i - centre), over the label's sum
        var turned = p.transpose(p.reshape(g, [groups, wide]))
        var level = p.sum(p.mul(turned, p.transpose(p.reshape(y, [groups, wide]))), [0])
        var flat = p.reshape(_spread(p, x, dims), [size, 1])
        slope = p.mul(member, p.sub(p.matmul(_own_places(p, dims), turned), level))
        slope = p.div(slope, p.sum(p.mul(member, flat), [0]))
        r.give(ii, p.reshape(p.sum(slope, [1]), dims))
        return True
    if not plain:
        var count = p.sum(member, [0])
        if not mean:
            var flat = p.reshape(_spread(p, x, dims), [size, 1])
            var centre = p.div(p.sum(p.mul(member, flat), [0]), count)
            slope = p.mul(member, p.sub(flat, centre))
            slope = p.div(slope, p.reshape(y, [1, groups])) if root else p.scale(slope, Float32(2))
        slope = p.div(slope, count)
    var total = p.sum(p.mul(slope, g), [1])
    r.give(ii, p.reshape(total, dims))
    return True


# ================================================================================================ interpolate: evaluation
def _axis_before(axis: Int, most: Int) -> Int:
    """How many of the values' axes stand before the points' (interpolate/admit.mojo `ip_axis_shape`)."""
    return axis + most + 1 if axis < 0 else axis


def _along_points(mut r: RuleBuild, i: Int, v: Int, before: Int) raises:
    """`give` to the points: v, whose axes from `before` on are theirs, summed over every other one."""
    var points = r.forward.shapes[i].ndim
    var table = _points_first(r.backward, v, before, points)
    var total = r.backward.sum(table, [1])
    r.give(i, r.backward.reshape(total, r.forward.shapes[i].dims()))


def _evaluate(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var name = call.name.copy()
    if name == "interpolate.interp":
        return _interp(call, r)
    if name == "interpolate.interp1d_values":
        if not _wants_only(call, r, [String("xnew"), String("y")]):
            return False
        var kind = call.text("kind", String("linear"))
        var degree = 0  # (the kinds that hold a value)
        if not call.is_text("kind") and call.at("kind") >= 0:
            degree = call.whole("kind", 1)
        elif kind == "linear" or kind == "slinear":
            degree = 1
        elif kind == "quadratic":
            degree = 2
        elif kind == "cubic":
            degree = 3
        return _line(call, r, _entry(call, String("x")), _entry(call, String("y")), _entry(call, String("xnew")), degree,
                     call.whole("axis", -1))
    if name == "interpolate.spalde":
        return _spalde(call, r)
    var pieces = name == "interpolate.ppoly" or name == "interpolate.bpoly"
    var spline = name == "interpolate.bspline" or name == "interpolate.splev"
    var points = String("xnew") if pieces else String("x")
    var values = String("c") if pieces or spline else String("yi")
    if name == "interpolate.floater_hormann_interpolate":
        values = String("values")
    if not _wants_only(call, r, [points, values]):
        return False
    var jx = _entry(call, points)
    var jc = _entry(call, values)
    if jx < 0 or jc < 0:
        return False
    var ix = call.array_inputs[jx]
    var ic = call.array_inputs[jc]
    if r.wants(ic) and not (pieces or spline):
        if len(_column_row(name)) == 0:  # (the monotone cubic's slopes switch with its values)
            return False
        return _both(call, r, jx, jc) if r.wants(ix) else _columns(call, r)
    if call.in_shapes[ic].count() > _MOST_PLACES:
        return False
    _refuse_places(call, r)
    var kept = _keep_others(r, call, -1)
    var y = r.keep_answer() if name == "interpolate.floater_hormann_interpolate" else -1
    var g = r.gradient()
    if y >= 0:
        _rational_slope(call, r, kept, y, g, jx, jc)
        return True
    if r.wants(ix):
        if not _slope_in_place(call, r, kept, g, jx, jc):
            return False
    if r.wants(ic):
        _local(call, r, kept, g, jx, jc, pieces)
    return True


def _refuse_places(call: RuleCall, mut r: RuleBuild) raises:
    """The guard of an evaluation: an answer that is not finite, or a rational function's weight past float32's numbers."""
    var flag = r.guard.sum(r.bad_answer(False), [0])
    var iw = call.array("wi")
    if iw >= 0:
        var w = r.guard.line(r.guard.values(iw, call.in_ids[iw]))
        var itself = r.guard.sub(w, w)
        var bad = r.guard.sub(r.guard.number(w, Float32(1)), r.guard.compare(RULE_EQ, itself, r.guard.number(w, Float32(0))))
        flag = r.guard.add(flag, r.guard.sum(bad, [0]))
    r.refuse_if(flag, String("a place of evaluation lies outside, or the answer is not finite"))


def _both(call: RuleCall, mut r: RuleBuild, jx: Int, jc: Int) raises -> Bool:
    """A global polynomial, a rational function or a grid whose places and values both need a gradient."""
    _refuse_places(call, r)
    var kept = _keep_others(r, call, -1)
    var y = r.keep_answer() if call.name == "interpolate.floater_hormann_interpolate" else -1
    var g = r.gradient()
    if y >= 0:
        _rational_slope(call, r, kept, y, g, jx, jc)
    elif not _slope_in_place(call, r, kept, g, jx, jc):
        return False
    return _column_terms(call, r, kept, g, _column_row(call.name))


def _slope_in_place(call: RuleCall, mut r: RuleBuild, kept: List[Int], g: Int, jx: Int, jc: Int) raises -> Bool:
    """The gradient of the places of evaluation: the function's next derivative there, times g."""
    var name = call.name.copy()
    var ix = call.array_inputs[jx]
    var c_dims = call.in_shapes[call.array_inputs[jc]].dims()
    var out_dims = call.out_shape.dims()
    if name == "interpolate.ndbspline" or name == "interpolate.ndppoly":
        var many = _grid_rank(call, String("t") if name == "interpolate.ndbspline" else String("x"))
        var last = call.in_shapes[ix].ndim - 1
        if last < 0:
            return False
        if many == 1 and (last == 0 or call.in_shapes[ix].d[last] != 1):
            last += 1  # (as many places on a line: interpolate/admit.mojo ip_asked_shape)
        elif call.in_shapes[ix].d[last] != many:
            return False
        var parts = List[Int]()
        for d in range(many):  # small-loop(the coordinates)
            var orders = String(", \"nu\": {\"@array\": [")
            for k in range(many):  # small-loop(as above)
                orders += (String(", ") if k > 0 else String("")) + ("1" if k == d else "0")
            var slope = _again(r.backward, call, name, kept, _settings(call, List[String]()) + orders + "]}", out_dims)
            var part = _points_first(r.backward, r.backward.mul(slope, g), 0, last)
            parts.append(r.backward.sum(part, [1]))
        r.give(ix, r.backward.reshape(r.backward.join(parts, 1), call.in_shapes[ix].dims()))
        return True
    var key = String("nu")
    var before: Int
    var degree: Int
    if name == "interpolate.ppoly" or name == "interpolate.bpoly":
        before = _axis_before(call.whole("axis", 0), len(c_dims) - 2)
        degree = c_dims[0] - 1
    elif name == "interpolate.bspline":
        before = _axis_before(call.whole("axis", 0), len(c_dims) - 1)
        degree = call.whole("k", 3)
    elif name == "interpolate.splev":
        key = String("der")
        before = len(c_dims) - 1
        degree = call.whole("k", 3)
    else:
        key = String("der")
        before = call.whole("axis", 0)
        if before < 0:
            before += len(c_dims)
        degree = 3 if name == "interpolate.pchip_interpolate" else c_dims[before] - 1
    var at = call.at(key)
    if at >= 0 and len(call.values[at].numbers) > 0:
        return False  # (several orders in one call)
    var order = call.whole(key, 0) + 1
    if order > degree:
        r.give_zero(ix)  # (the derivative of a constant piece; the coefficients' own gradient is the caller's to give)
        return True
    var skipped: List[String] = [key.copy()]
    var settings = _settings(call, skipped) + ", \"" + key + "\": " + String(order)
    if name == "interpolate.splev":
        # (what 'const' answers outside is constant: its derivative is what 'zeros' answers)
        var ext = call.text("ext", String(""))
        if ext == "const" or (ext.byte_length() == 0 and call.whole("ext", 0) == 3):
            skipped.append(String("ext"))
            settings = _settings(call, skipped) + ", \"der\": " + String(order) + ", \"ext\": 1"
    var slope = _again(r.backward, call, name, kept, settings, out_dims)
    _along_points(r, ix, r.backward.mul(slope, g), before)
    return True


def _bspline(mut p: RuleProgram, t: Int, c: Int, at: Int, k: Int, nu: Int, periodic: Bool, dims: List[Int]) raises -> Int:
    """interpolate.bspline, its end pieces going on outside."""
    return p.call(String("interpolate.bspline"), [t, c, at],
                  String("\"t\": {\"@input\": 0}, \"c\": {\"@input\": 1}, \"x\": {\"@input\": 2}, \"k\": ") + String(k)
                  + ", \"nu\": " + String(nu) + ", \"extrapolate\": " + ("\"periodic\"" if periodic else "true"), dims)


def _interval(mut p: RuleProgram, t: Int, k: Int, n: Int, at: Int, m: Int, periodic: Bool) raises -> Int:
    """(m,): the first of the k + 1 of n B-splines over the knots t that are not 0 at each place, or with k = 0 the number of
    the piece between the breakpoints t: the spline of degree 0 over the inner knots whose values are 0, 1, 2, .., which the
    library reads in the interval it reads the others in (core/spline_cells.mojo bs_interval). On the device, where
    bspline_design_matrix reads its points on the host."""
    return _bspline(p, p.narrow(t, 0, k, n - k + 1), _counting(p, n - k), at, 0, 0, periodic, [m])


def _bases(mut p: RuleProgram, t: Int, k: Int, n: Int, at: Int, m: Int, nu: Int) raises -> Int:
    """(m, 1, k + 1): the splines of order nu of the coefficients `_tiles`."""
    return p.reshape(_bspline(p, t, _tiles(p, n, k + 1), at, k, nu, False, [m, k + 1]), [m, 1, k + 1])


def _spline_back(mut p: RuleProgram, t: Int, k: Int, n: Int, at: Int, m: Int, nu: Int, g: Int) raises -> Int:
    """(n, curves): the gradient of the coefficients of the spline read at m places, g (m, curves)."""
    var picked = _Picked(p, _interval(p, t, k, n, at, m, False), m, n, k + 1, False)
    var table = _bases(p, t, k, n, at, m, nu)
    return picked.back(p, table, p.reshape(g, [m, 1, p.dim(g, 1)]))


def _knots(mut p: RuleProgram, x: Int, n: Int, k: Int, more: String, count: Int) raises -> Int:
    """The knots interpolate.make_interp_spline takes for n places x (they do not hang on the values: x stands for them)."""
    return p.call(String("interpolate.make_interp_spline"), [x, x],
                  String("\"x\": {\"@input\": 0}, \"y\": {\"@input\": 1}, \"k\": ") + String(k) + more, [count])


def _fit_back(mut p: RuleProgram, x: Int, n: Int, t: Int, count: Int, g: Int, k: Int, left: Int, right: Int) raises -> Int:
    """(n, curves): A^-T g, the gradient of the values at the n places x of the spline with `count` coefficients through them,
    g (count, curves) theirs. A has a row a condition: the derivative of order `left` at the first place (0: none), the
    values, the derivative of order `right` at the last. Its row i holds the splines i - k .. i + k at most (Schoenberg and
    Whitney's condition), so its transpose is a band of k diagonals a side."""
    var q = k + 1
    var tables = List[Int]()
    var firsts = List[Int]()
    if left > 0:
        var end = p.narrow(x, 0, 0, 1)
        tables.append(_bases(p, t, k, count, end, 1, left))
        firsts.append(_interval(p, t, k, count, end, 1, False))
    tables.append(_bases(p, t, k, count, x, n, 0))
    firsts.append(_interval(p, t, k, count, x, n, False))
    if right > 0:
        var end = p.narrow(x, 0, n - 1, 1)
        tables.append(_bases(p, t, k, count, end, 1, right))
        firsts.append(_interval(p, t, k, count, end, 1, False))
    var picked = _Picked(p, p.join(firsts, 0), count, count, q, False)
    var own = picked.weights(p, p.reshape(p.join(tables, 0), [count, q]))
    var rows = p.reshape(_counting(p, count), [count, 1])
    var diagonal = p.add(p.sub(picked.at, rows), p.full([1, 1], Float32(k)))
    var band = p.transpose(_add_at(p, [count, 2 * k + 1], [rows, diagonal], [count, q], own))
    var solved = p.call(String("linalg.solve_banded"), [band, g],
                        String("\"l\": ") + String(k) + ", \"u\": " + String(k)
                        + ", \"ab\": {\"@input\": 0}, \"b\": {\"@input\": 1}", [count, p.dim(g, 1)])
    return p.narrow(solved, 0, 1 if left > 0 else 0, n)


def _spalde(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """spalde: the derivatives of orders 0 .. k of one curve at each place. The slope in the place of order nu is the answer's
    own order nu + 1 (0 for the last)."""
    var ix = call.array("x")
    var it = call.array("t")
    var ic = call.array("c")
    if ix < 0 or it < 0 or ic < 0 or not _wants_only(call, r, [String("x"), String("c")]):
        return False
    var k = call.whole("k", 3)
    var n = call.in_shapes[it].count() - k - 1
    var m = call.in_shapes[ix].count()
    if n > _MOST_PLACES or call.out_shape.count() != m * (k + 1):
        return False
    r.refuse_answer(False, String("the answer is not finite"))
    var x = r.keep_input(ix)
    var t = r.keep_input(it)
    var y = r.keep_answer()
    var g = r.gradient()
    ref p = r.backward
    x = p.reshape(p.values(x, call.in_ids[ix]), [m])
    t = p.reshape(p.values(t, call.in_ids[it]), [n + k + 1])
    g = p.reshape(g, [m, k + 1])
    if r.wants(ix) and k > 0:
        var next = p.narrow(p.reshape(y, [m, k + 1]), 1, 1, k)
        r.give(ix, p.reshape(p.sum(p.mul(next, p.narrow(g, 1, 0, k)), [1]), call.in_shapes[ix].dims()))
    elif k == 0:
        r.give_zero(ix)  # (a curve of steps does not move with its place)
    if r.wants(ic):
        var tables = List[Int]()
        for nu in range(k + 1):  # small-loop(the orders of derivative)
            tables.append(_bases(p, t, k, n, x, m, nu))
        var picked = _Picked(p, _interval(p, t, k, n, x, m, False), m, n, k + 1, False)
        var made = picked.back(p, p.join(tables, 1), p.reshape(g, [m, k + 1, 1]))
        r.give(ic, p.reshape(p.fit(made, 0, call.in_shapes[ic].count()), call.in_shapes[ic].dims()))
    return True


def _rational_slope(call: RuleCall, mut r: RuleBuild, kept: List[Int], y: Int, g: Int, jx: Int, jc: Int) raises:
    """floater_hormann_interpolate in the places. The library answers no derivative of it, so it is taken here from the
    weights it does answer (floater_hormann_weights): with j the point nearest to x, d = x - x_j and A_i = w_i / (x - x_i),
        E = w_j + d sum' A_i,  r' = (w_j sum' A_i (f_i - f_j) / E + d sum' A_i (r - f_i) / (x - x_i)) / E,
    the sums without j: no quotient by d, so a place on a point needs no form of its own. Places times points numbers (at most
    4096 points)."""
    var ix = call.array_inputs[jx]
    if not r.wants(ix):
        return
    ref p = r.backward
    var ic = call.array_inputs[jc]
    var c_dims = call.in_shapes[ic].dims()
    var axis = call.whole("axis", 0)
    if axis < 0:
        axis += len(c_dims)
    var n = c_dims[axis]
    var m = call.in_shapes[ix].count()
    var jp = _entry(call, String("points"))
    var jw = _entry(call, String("wi"))
    var points = p.reshape(p.values(kept[jp], call.in_ids[call.array_inputs[jp]]), [1, n])
    var weights = p.values(kept[jw], call.in_ids[call.array_inputs[jw]])  # (an argument the function requires)
    var x = p.reshape(p.values(kept[jx], call.in_ids[ix]), [m, 1])
    var shares = _points_first(p, g, axis, call.in_shapes[ix].ndim)  # (m, curves)
    var answers = _points_first(p, y, axis, call.in_shapes[ix].ndim)
    # the curves weighed by g are one curve a place: f (m, n), r (m, 1)
    var f = p.matmul(shares, p.transpose(_axis_front(p, p.values(kept[jc], call.in_ids[ic]), axis)))
    var away = p.sub(x, points)
    var nearest = p.node(_OP_ARGMAX, [p.scale(p.abs(away), Float32(-1))], [1, 1, 1], List[Float32](), ShapeN.of([m, 1]))
    var own = p.compare(RULE_EQ, p.reshape(_counting(p, n), [1, n]), nearest)
    var names: List[String] = [String("N"), String("d"), String("w"), String("f"), String("r")]
    var values: List[Int] = [own, away, p.reshape(weights, [1, n]), f, p.sum(p.mul(shares, answers), [1])]
    var first = _formula(p, String("A=where(N,0,w/where(N,1,d));A&N*w&N*f&N*d&A*(r-f)/where(N,1,d)"), names, values,
                         List[String]())
    var sums = List[Int]()
    for k in range(5):  # small-loop(the five sums over the points)
        sums.append(p.sum(first[k], [1]))
    var there = p.sum(p.mul(first[0], p.sub(f, sums[2])), [1])
    var made = _formula(p, String("E=w+d*A;(w*q/E+d*s)/E"),
                        [String("A"), String("w"), String("d"), String("s"), String("q")],
                        [sums[0], sums[1], sums[3], sums[4], there], List[String]())
    r.give(ix, p.reshape(made[0], call.in_shapes[ix].dims()))


def _local(call: RuleCall, mut r: RuleBuild, kept: List[Int], g: Int, jx: Int, jc: Int, pieces: Bool) raises:
    """The gradient of the coefficients c (the module's A LOCAL SUM)."""
    var name = call.name.copy()
    var ix = call.array_inputs[jx]
    var ic = call.array_inputs[jc]
    var c_dims = call.in_shapes[ic].dims()
    var m = call.in_shapes[ix].count()
    var curves_first = name == "interpolate.splev" and len(c_dims) > 1
    var lead = 2 if pieces else 1
    ref p = r.backward
    var x = p.reshape(p.values(kept[jx], call.in_ids[ix]), [m])
    var periodic = call.text("extrapolate", String("")) == "periodic"
    var arrays = kept.copy()
    arrays[jx] = x
    var settings = _settings(call, [String("axis")])
    var before = len(c_dims) - 1 if curves_first else (
        0 if name == "interpolate.splev" else _axis_before(call.whole("axis", 0), len(c_dims) - lead))
    var weights = _points_first(p, g, before, call.in_shapes[ix].ndim)  # (m, curves)
    var curves = p.dim(weights, 1)
    if pieces:
        var k = c_dims[0]
        var count = c_dims[1]
        arrays[jc] = _spread(p, p.reshape(_eye(p, k), [k, 1, k]), [k, count, k])
        var basis = _again(p, call, name, arrays, settings, [m, k])
        var breaks = p.values(kept[_entry(call, String("x"))], call.in_ids[call.array(String("x"))])
        var piece = _interval(p, breaks, 0, count, x, m, periodic)
        var rows = p.mul(p.reshape(basis, [m, k, 1]), p.reshape(weights, [m, 1, curves]))
        var sums = _add_at(p, [count, k, curves], [piece], [m], rows)
        r.give(ic, p.reshape(p.permute(sums, [1, 0, 2]), c_dims))
        return
    var k = call.whole("k", 3)
    var held = c_dims[len(c_dims) - 1] if curves_first else c_dims[0]
    var it = call.array("t")
    var n = call.in_shapes[it].count() - k - 1
    var tiles = _tiles(p, held, k + 1)
    var basis: Int
    if name == "interpolate.splev":
        arrays[jc] = p.transpose(tiles)
        basis = p.transpose(_again(p, call, name, arrays, settings, [k + 1, m]))
    else:
        arrays[jc] = tiles
        basis = _again(p, call, name, arrays, settings, [m, k + 1])
    var knots = p.values(kept[_entry(call, String("t"))], call.in_ids[it])
    var picked = _Picked(p, _interval(p, knots, k, n, x, m, periodic), m, n, k + 1, False)
    var made = picked.back(p, p.reshape(basis, [m, 1, k + 1]), p.reshape(weights, [m, 1, curves]))
    var sums = p.fit(made, 0, held)
    if curves_first:
        sums = p.transpose(sums)
    r.give(ic, p.reshape(sums, c_dims))


def _interp(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """interp: y = f_i + s (x - x_i), s = (f_{i+1} - f_i) / (x_{i+1} - x_i), between two sample points, a constant outside.
    With w = (x - x_i) / (x_{i+1} - x_i): dy = s dx + (1 - w) (df_i - s dx_i) + w (df_{i+1} - s dx_{i+1})."""
    var ix = call.array("x")
    var ip = call.array("xp")
    var iy = call.array("fp")
    if ix < 0 or ip < 0 or iy < 0 or call.at("period") >= 0:
        return False
    var n = call.in_shapes[ip].count()
    var m = call.in_shapes[ix].count()
    if n < 2 or n > _MOST_PLACES:
        return False
    r.refuse_answer(False, String("the answer is not finite"))
    var x = r.keep_input(ix)
    var xp = r.keep_input(ip)
    var fp = r.keep_input(iy)
    var g = r.gradient()
    ref p = r.backward
    x = p.reshape(p.values(x, call.in_ids[ix]), [m, 1])
    xp = p.reshape(p.values(xp, call.in_ids[ip]), [n, 1])
    fp = p.reshape(p.values(fp, call.in_ids[iy]), [n, 1])
    g = p.reshape(g, [m, 1])
    var piece = _interval(p, p.reshape(xp, [n]), 0, n - 1, p.reshape(x, [m]), m, False)
    var names: List[String] = [String("x"), String("G"), String("l"), String("h"), String("a"), String("b"), String("e"),
                               String("f")]
    var values: List[Int] = [x, g]
    for which in range(4):  # small-loop(the piece's ends: their points, their values)
        values.append(_index(p, p.narrow(xp if which < 2 else fp, 0, which % 2, n - 1), [piece], [m]))
    values.append(p.narrow(xp, 0, 0, 1))
    values.append(p.narrow(xp, 0, n - 1, 1))
    var text = String("I=where(lt(x,e),0,where(gt(x,f),0,G));w=(x-l)/(h-l);s=(b-a)/(h-l);")
    text += "I*s&I*(1-w)&I*w&-I*s*(1-w)&-I*s*w&where(lt(x,e),G,0)&where(gt(x,f),G,0)"
    var made = _formula(p, text, names, values, List[String]())
    r.give(ix, p.reshape(made[0], call.in_shapes[ix].dims()))
    for which in range(2):  # small-loop(the values, then the points)
        var i = iy if which == 0 else ip
        if not r.wants(i):
            continue
        var low = _add_at(p, [n - 1, 1], [piece], [m], made[1 + 2 * which])
        var high = _add_at(p, [n - 1, 1], [piece], [m], made[2 + 2 * which])
        var total = p.add(p.pad(low, 0, 0, 1), p.pad(high, 0, 1, 0))
        if which == 0:
            if call.at("left") < 0:
                total = p.add(total, p.pad(p.sum(made[5], [0]), 0, 0, n - 1))
            if call.at("right") < 0:
                total = p.add(total, p.pad(p.sum(made[6], [0]), 0, n - 1, 0))
        r.give(i, p.reshape(total, call.in_shapes[i].dims()))
    return True


def _held_back(call: RuleCall, mut p: RuleProgram, kept: List[Int], jy: Int, axis: Int, n: Int, asked: List[Int],
               g: Int) raises -> Int:
    """(n, curves): the gradient of values of which each answer is one, g (points, curves). Which one it is the function says
    itself: its answer for the values 1, 2, 3, .. (0: a number that fills what lies outside)."""
    var arrays = kept.copy()
    for j in range(len(arrays)):  # small-loop(the node's array arguments)
        if call.array_keys[j].startswith("fill_value"):
            arrays[j] = -1
    var line = _counting(p, n)
    arrays[jy] = p.add(line, p.number(line, Float32(1)))
    var settings = _settings(call, [String("fill_value"), String("fill_value_above"), String("axis")])
    if call.name != "interpolate.nearest_nd_interpolator":
        settings += ", \"fill_value\": " + ("\"extrapolate\"" if _goes_on(call) else "0.0")
    if axis >= 0:
        settings += ", \"axis\": 0"
    var m = _count(asked, 0, len(asked))
    var which = p.reshape(_again(p, call, call.name, arrays, settings, asked), [m])
    var held = p.compare(RULE_GT, which, p.number(which, Float32(0)))
    var place = p.mul(p.sub(which, p.number(which, Float32(1))), held)
    return _add_at(p, [n, p.dim(g, 1)], [place], [m], p.mul(g, p.reshape(held, [m, 1])))


def _goes_on(call: RuleCall) -> Bool:
    """The caller asked for the end pieces outside the data (fill_value 'extrapolate')."""
    return call.text("fill_value", String("")) == "extrapolate"


def _line(call: RuleCall, mut r: RuleBuild, jx: Int, jy: Int, jn: Int, degree: Int, along: Int) raises -> Bool:
    """Data on a line read at places: interp1d_values, and griddata in one dimension (arguments jx, jy and jn: the data's
    places, values along axis `along`, the places asked for). The spline of its degree through the sorted data
    (make_interp_spline and bspline, the calls the kind is): its slope in the places, 0 where a number fills what lies outside;
    the values' gradient by its two adjoints. Degree 0: each answer is one of the values, and does not move with its place."""
    if jx < 0 or jy < 0 or jn < 0:
        return False
    var iy = call.array_inputs[jy]
    var inew = call.array_inputs[jn]
    var y_dims = call.in_shapes[iy].dims()
    var axis = along + len(y_dims) if along < 0 else along
    if axis < 0 or axis >= len(y_dims) or y_dims[axis] > _MOST_PLACES:
        return False
    var n = y_dims[axis]
    var k = degree if n > 1 else 0
    if n <= k:
        return False
    r.refuse_answer(False, String("a place of evaluation lies outside, or the answer is not finite"))
    var kept = _keep_others(r, call, -1)
    var g = r.gradient()
    ref p = r.backward
    var m = call.in_shapes[inew].count()
    var asked = call.in_shapes[inew].dims()
    g = _points_first(p, g, axis, len(asked))
    if k == 0:
        if r.wants(iy):
            var keyed = axis if call.name == "interpolate.interp1d_values" else -1
            r.give(iy, _axis_home(p, _held_back(call, p, kept, jy, keyed, n, asked, g), y_dims, axis))
        r.give_zero(inew)  # (an answer does not move with its place: lane w927a, it was refused by its name)
        return True
    var x = p.reshape(p.values(kept[jx], call.in_ids[call.array_inputs[jx]]), [n])
    var at = p.reshape(p.values(kept[jn], call.in_ids[inew]), [m])
    # (the function sorts the data: the data's numbers in ascending order of their places)
    var order = p.node(_OP_TOPK, [x], [n, 0, 0], List[Float32](), ShapeN.of([n]))
    x = _take(p, x, order, n)
    if not _goes_on(call):
        var inside = p.mul(p.compare(RULE_GE, at, p.narrow(x, 0, 0, 1)), p.compare(RULE_LE, at, p.narrow(x, 0, n - 1, 1)))
        g = p.mul(g, p.reshape(inside, [m, 1]))
    var t = -1
    if r.wants(inew):
        var values = _take(p, _axis_front(p, p.values(kept[jy], call.in_ids[iy]), axis), order, n)
        var curves = p.dim(values, 1)
        t = p.call(String("interpolate.make_interp_spline"), [x, values],
                   String("\"x\": {\"@input\": 0}, \"y\": {\"@input\": 1}, \"k\": ") + String(k), [n + k + 1])
        var slope = _bspline(p, t, p.output(t, 1, [n, curves]), at, k, 1, False, [m, curves])
        r.give(inew, p.reshape(p.sum(p.mul(slope, g), [1]), asked))
    if r.wants(iy):
        if t < 0:
            t = _knots(p, x, n, k, String(""), n + k + 1)
        var made = _spline_back(p, t, k, n, at, m, 0, g)
        if k > 1:  # (of degree 1 the coefficients are the values)
            made = _fit_back(p, x, n, t, n, made, k, 0, 0)
        r.give(iy, _axis_home(p, _scatter(p, made, order, n), y_dims, axis))
    return True


# ================================================================================================ interpolate: columns
def _columns(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var row = _column_row(call.name)
    if len(row) == 0 or call.output != atol(row[3]):
        return False
    if call.name == "interpolate.rbf_interpolator":
        return _radial(call, r, row)  # lane w1026: the data, and the points asked for
    if not _wants_only(call, r, [row[1].copy()]) or call.text("method", String("")) == "pchip":
        return False
    r.refuse_answer(False, String("a place of evaluation lies outside, or the answer is not finite"))
    var kept = _keep_others(r, call, _entry(call, row[1]))
    var g = r.gradient()
    return _column_terms(call, r, kept, g, row)


def _radial(call: RuleCall, mut r: RuleBuild, row: List[String]) raises -> Bool:
    """rbf_interpolator (lane w1026). In the data d: the transposed evaluation (`_column_terms`). In the points x asked for,
    (m, D): the function's own derivatives of the values along the coordinates (gradient=True: (m, ..., D), by the kernel's
    derivative and the monomials' at the coefficients of the same solve), times g, summed over the data's own axes: one
    call more, in the memory of the answer times D. Of the derivatives themselves (a call with gradient=True) the rule
    serves d alone: the function answers no second derivative."""
    if not _wants_only(call, r, [String("d"), String("x")]):
        return False
    var jd = _entry(call, String("d"))
    var jx = _entry(call, String("x"))
    if jd < 0 or jx < 0:
        return False
    var idd = call.array_inputs[jd]
    var ix = call.array_inputs[jx]
    var out_dims = call.out_shape.dims()
    var slopes_asked = call.truth("gradient", False)
    if r.wants(ix) and (slopes_asked or call.in_shapes[ix].ndim != 2 or len(out_dims) < 1):
        return False
    if slopes_asked and call.in_shapes[idd].ndim > 1:
        # (the derivatives' axis stands behind the data's own, where a column's answer has the points' axes together)
        return False
    r.refuse_answer(False, String("a place of evaluation lies outside, or the answer is not finite"))
    var kept = _keep_others(r, call, -1 if r.wants(ix) else jd)
    var g = r.gradient()
    if r.wants(idd):
        if not _column_terms(call, r, kept, g, row):
            return False
    if r.wants(ix):
        var m = out_dims[0]
        var wide = call.in_shapes[ix].d[1]
        var rest = _count(out_dims, 1, len(out_dims))
        var slope_dims = out_dims.copy()
        slope_dims.append(wide)
        var skipped: List[String] = [String("gradient")]
        var slopes = _again(r.backward, call, call.name, kept, _settings(call, skipped) + ", \"gradient\": true",
                            slope_dims)
        var weighed = r.backward.mul(r.backward.reshape(slopes, [m, rest, wide]), r.backward.reshape(g, [m, rest, 1]))
        r.give(ix, r.backward.reshape(r.backward.sum(weighed, [1]), call.in_shapes[ix].dims()))
    return True


def _column_terms(call: RuleCall, mut r: RuleBuild, kept: List[Int], g: Int, row: List[String]) raises -> Bool:
    """The gradient of the argument of `row`: L^T g, L the function of the identity matrix in that argument's place (the
    module's THE COLUMNS). An array that fills a part of the answer is left out there. Where the library has the
    transposed evaluation itself (`_transposed`, lane w1026), that is the gradient and no column is made."""
    if _transposed(call, r, kept, g, row):
        return True
    var omitted = rule_cut(row[6], ord(","))
    var by_axis = row[2] == "0"
    if by_axis:
        omitted.append(String("axis"))
    var settings = _settings(call, omitted)
    if by_axis:
        settings += ", \"axis\": 0"
    var fills = False
    for k in range(len(omitted)):  # small-loop(a few names)
        fills = fills or omitted[k] == "fill_value"
    if fills:
        # a number that fills what lies outside adds nothing that moves; None and 'extrapolate' are the end pieces
        var at = -1
        for k in range(len(call.keys)):  # small-loop(the node's named values)
            if call.keys[k] == "fill_value":
                at = k
        if at >= 0 and call.values[at].kind == SCHEMA_VALUE_TEXT:
            settings += ", \"fill_value\": \"" + call.values[at].text + "\""
        elif at >= 0 and call.values[at].kind == SCHEMA_VALUE_NONE:
            settings += ", \"fill_value\": null"
        else:
            settings += ", \"fill_value\": 0.0"
    ref p = r.backward
    var j = _entry(call, row[1])
    var i = call.array_inputs[j]
    var dims = call.in_shapes[i].dims()
    var lead = atol(row[2])
    var axis = 0
    if by_axis:
        axis = call.whole("axis", atol(row[5]))
        if axis < 0:
            axis += len(dims)
        lead = 1
    elif lead < 0:  # one or two axes for each axis of the grid
        lead = _grid_rank(call, String("points") if lead == -1 else (String("t") if lead == -2 else String("x"))) * (
            2 if lead == -3 else 1)
    if axis < 0 or axis >= len(dims) or lead < 1 or lead > len(dims):
        return False
    # the argument's mixed axes in front: (N, curves)
    var front = List[Int]()
    if by_axis:
        front.append(dims[axis])
    var rest = List[Int]()
    for d in range(len(dims)):  # small-loop(the axes)
        if by_axis:
            if d != axis:
                rest.append(dims[d])
        elif d < lead:
            front.append(dims[d])
        else:
            rest.append(dims[d])
    var count = _count(front, 0, len(front))
    # the answer's axes that are not the curves': together, at the axis' place or in front
    var made = call.out_shape.ndim - len(rest)
    if made < 0:
        return False
    var place = axis if by_axis and row[4] == "1" else 0
    var weights = _points_first(p, g, place, made)
    var out_dims = call.out_shape.dims()
    var table_dims = List[Int]()
    for d in range(made):  # small-loop(the axes)
        table_dims.append(out_dims[place + d])
    table_dims.append(count)
    var shape = front.copy()
    shape.append(count)
    var arrays = kept.copy()
    arrays[j] = p.reshape(_eye(p, count), shape)
    for q in range(len(call.array_keys)):  # small-loop(the node's array arguments)
        for o in range(len(omitted)):  # small-loop(a few names)
            if call.array_keys[q] == omitted[o]:
                arrays[q] = -1
    var table: Int
    if atol(row[3]) == 0:
        table = _again(p, call, call.name, arrays, settings, table_dims)
    else:  # (insert's coefficients are its second output; its first, the knots, has their padded number)
        table = p.output(_again(p, call, call.name, arrays, settings, [table_dims[0]]), atol(row[3]), table_dims)
    table = p.reshape(table, [_count(table_dims, 0, made), count])
    var gradient = p.matmul(p.transpose(table), weights)
    if by_axis:
        r.give(i, _axis_home(p, gradient, dims, axis))
        return True
    for d in range(len(rest)):  # small-loop(the axes)
        front.append(rest[d])
    r.give(i, p.reshape(gradient, front))
    return True


def _distinct_given(call: RuleCall, name: String) raises -> Bool:
    """Array argument `name` was written as numbers in the node's arguments and no two of them are equal. A tensor's
    numbers are not known where a rule is made: False. Once per binding of a rule that asks."""
    var doc = JsonDoc()
    var raw = List[UInt8](capacity=max(call.arguments.byte_length(), 1))
    raw.extend(call.arguments.as_bytes())
    var root = json_parse(doc, raw)
    var held = json_member(doc, root, name)
    if held < 0:
        return False
    if json_kind(doc, held) != JSON_ARRAY:  # (a list as the caller wrote it, or the saved form of an array)
        held = json_member(doc, held, "@array")
    if held < 0 or json_kind(doc, held) != JSON_ARRAY:
        return False
    var numbers = List[Float64]()
    for k in range(json_count(doc, held)):  # small-loop(the nodes the call wrote out: at most 4096)
        var item = json_item(doc, held, k)
        if json_kind(doc, item) != JSON_NUMBER:
            return False
        numbers.append(json_number_value(doc.text[item].copy()))
    # (a node given several times stands for derivatives, side by side: equal neighbours are what is asked)
    for k in range(1, len(numbers)):  # small-loop(as above)
        for j in range(k):  # small-loop(as above, once per binding: the nodes of one polynomial)
            if numbers[j] == numbers[k]:
                return False
    return len(numbers) > 0


def _transposed(call: RuleCall, mut r: RuleBuild, kept: List[Int], g: Int, row: List[String]) raises -> Bool:
    """L^T g by the library's own TRANSPOSED EVALUATION (lane w1026; lane w992's entries, interpolate/back_cells.mojo), in
    the memory of the answer and of the values, where the columns hold answers times values numbers:
      barycentric_interpolate (der=0), krogh_interpolate (der=0, nodes written out and all different: the polynomial
      does not depend on how it is written), floater_hormann_interpolate (its wi)
                              sum over the points of g times the polynomial that is 1 at node i:
                              interpolate.barycentric_interpolate_backward(g, xi, x, axis, wi=, rng=)
      rbf_interpolator        the interpolant's equations are symmetric: one solve with the kernels at the points times g:
                              interpolate.rbf_interpolator_backward(g, y, x, the call's own parameters)
    False: the library has none for these arguments (a derivative of the polynomial, a node given several times, whose yi
    then holds derivatives, nodes that are a tensor's, rbf's own derivatives): the columns. Once per binding."""
    var name = call.name.copy()
    var j = _entry(call, row[1])
    if j < 0:
        return False
    var i = call.array_inputs[j]
    var dims = call.in_shapes[i].dims()
    var jx = _entry(call, String("x"))
    if name == "interpolate.rbf_interpolator":
        var jy = _entry(call, String("y"))
        if jx < 0 or jy < 0 or call.truth("gradient", False):
            return False
        var args: List[Int] = [g, kept[jy], kept[jx]]
        var members = rule_mark(String("dy"), 0) + ", " + rule_mark(String("y"), 1) + ", " + rule_mark(String("x"), 2)
        var js = _entry(call, String("smoothing_points"))
        if js >= 0:
            members += ", " + rule_mark(String("smoothing_points"), len(args))
            args.append(kept[js])
        var skipped: List[String] = [String("gradient")]
        r.give(i, r.backward.call(String("interpolate.rbf_interpolator_backward"), args,
                                  members + _settings(call, skipped), dims))
        return True
    var rational = name == "interpolate.floater_hormann_interpolate"
    var newton = name == "interpolate.krogh_interpolate"
    if not (rational or newton or name == "interpolate.barycentric_interpolate"):
        return False
    var jn = _entry(call, String("points") if rational else String("xi"))
    if jx < 0 or jn < 0:
        return False
    if not rational:
        var at = call.at("der")
        if at >= 0 and (len(call.values[at].numbers) > 0 or call.whole("der", 0) != 0):
            return False
    if newton and not _distinct_given(call, String("xi")):
        return False
    var args: List[Int] = [g, kept[jn], kept[jx]]
    var members = rule_mark(String("dy"), 0) + ", " + rule_mark(String("xi"), 1) + ", " + rule_mark(String("x"), 2)
    var jw = _entry(call, String("wi"))
    if jw >= 0:
        members += ", " + rule_mark(String("wi"), len(args))
        args.append(kept[jw])
    elif rational:
        return False  # (the function requires its weights)
    members += ", \"axis\": " + String(call.whole("axis", atol(row[5])))
    if call.at("rng") >= 0 and not rational and not newton:
        members += ", \"rng\": " + String(call.whole("rng", 0))  # (the order the weights' products take the nodes in)
    r.give(i, r.backward.call(String("interpolate.barycentric_interpolate_backward"), args, members, dims))
    return True


def _grid_rank(call: RuleCall, name: String) -> Int:
    """How many axes a list of axes `name` names: an array each, or the rows of one table."""
    var many = 0
    for q in range(len(call.array_keys)):  # small-loop(the grid's axes)
        many += 1 if call.array_keys[q] == name else 0
    var i = call.array(name)
    return call.in_shapes[i].d[0] if many == 1 and call.in_shapes[i].ndim == 2 else many


def _entries(call: RuleCall, name: String) -> List[Int]:
    """The places of every array argument `name` among the node's: the items of a list."""
    var found = List[Int]()
    for j in range(len(call.array_keys)):  # small-loop(the node's array arguments)
        if call.array_keys[j] == name:
            found.append(j)
    return found^


# ================================================================================================ interpolate: pieces
def _by_piece(mut p: RuleProgram, name: String, x: Int, k: Int, m: Int, made: Int, more: String, g: Int) raises -> Int:
    """(k, m, curves): the gradient of the coefficients c of `name`, which turns each piece's k into `made` others, g (made, m,
    curves): what it makes of coefficients that are 1 in one power of every piece."""
    var c = _spread(p, p.reshape(_eye(p, k), [k, 1, k]), [k, m, k])
    var table = p.call(name, [c, x], String("\"c\": {\"@input\": 0}, \"x\": {\"@input\": 1}") + more, [made, m, k])
    var turned = p.matmul(p.permute(table, [1, 2, 0]), p.permute(g, [1, 0, 2]))
    return p.permute(turned, [1, 0, 2])


def _integral_back(mut p: RuleProgram, g: Int, width: Int, bernstein: Bool) raises -> Int:
    """(k, m, curves): the adjoint of one step of a piecewise polynomial's antiderivative, g (k + 1, m, curves), the pieces'
    widths (m,). In powers, the highest first: coefficient q over k - q, and a constant that is the sum of the pieces'
    integrals before it, sum_q c_q h^(k - q) / (k - q). In Bernstein's basis: h / k times the running sum of a piece's
    coefficients, and that constant in every one."""
    var k = p.dim(g, 0) - 1
    var m = p.dim(g, 1)
    var curves = p.dim(g, 2)
    var h = p.reshape(width, [1, m, 1])
    var constant = p.sum(g, [0]) if bernstein else p.narrow(g, 0, k, 1)
    var shape = p.shapes[constant]
    var later = p.node(_OP_CUMSUM, [constant], [1, 1, 1], List[Float32](), shape)  # over the pieces behind each one
    if bernstein:
        var whole = p.shapes[g]
        var above = p.narrow(p.node(_OP_CUMSUM, [g], [0, 1, 1], List[Float32](), whole), 0, 0, k)
        return p.mul(p.add(above, later), p.scale(h, Float32(1) / Float32(k)))
    var rows = List[Int]()
    var power = h
    for back in range(k):  # small-loop(the powers, the lowest first)
        var own = p.add(p.narrow(g, 0, k - 1 - back, 1), p.mul(later, power))
        rows.append(p.reshape(p.scale(own, Float32(1) / Float32(back + 1)), [1, m, curves]))
        if back + 1 < k:
            power = p.mul(power, h)
    var turned = List[Int]()
    for q in range(k):  # small-loop(as above)
        turned.append(rows[k - 1 - q])
    return p.join(turned, 0)


def _hermite_back(mut p: RuleProgram, x: Int, n: Int, g: Int, slopes: Bool) raises -> Int:
    """(n, curves): the gradient of the values, or (`slopes`) of the slopes, of interpolate.cubic_hermite_spline at n places x,
    g (4, n - 1, curves). A piece reads its two ends."""
    var ends = _tiles(p, n, 2)
    var none = p.full([n, 2], Float32(0))
    var table = p.call(String("interpolate.cubic_hermite_spline"), [x, none if slopes else ends, ends if slopes else none],
                       String("\"x\": {\"@input\": 0}, \"y\": {\"@input\": 1}, \"dydx\": {\"@input\": 2}"), [4, n - 1, 2])
    var picked = _Picked(p, _counting(p, n - 1), n - 1, n, 2, False)
    return picked.back(p, p.permute(table, [1, 0, 2]), p.permute(g, [1, 0, 2]))


def _widths(mut p: RuleProgram, x: Int, m: Int) raises -> Int:
    """The m differences of m + 1 numbers."""
    return p.sub(p.narrow(x, 0, 1, m), p.narrow(x, 0, 0, m))


def _pieces(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """The calculus of piecewise polynomials: linear in the coefficients c (module's A LOCAL SUM; a running sum for the
    antiderivative), and cubic_hermite_spline, linear in the values and the slopes. The second output, the breakpoints, does
    not hang on them."""
    var name = call.name.copy()
    var hermite = name == "interpolate.cubic_hermite_spline"
    var served: List[String] = [String("c")]
    if hermite:
        served = [String("y"), String("dydx")]
    if not _wants_only(call, r, served):
        return False
    if call.output != 0:
        r.zero_rest()  # (the breakpoints: lane w927a, nothing was given and the backward was refused)
        return True
    var ix = call.array("t") if name == "interpolate.ppoly_from_spline" else call.array("x")
    var ic = call.array("y") if hermite else call.array("c")
    if ix < 0 or ic < 0 or call.in_shapes[ix].count() > _MOST_PLACES:
        return False
    var c_dims = call.in_shapes[ic].dims()
    var out_dims = call.out_shape.dims()
    r.refuse_answer(False, String("a bound of the integral lies outside, or the answer is not finite"))
    var places = call.in_shapes[ix].count()
    var x = r.keep_input(ix)
    if name == "interpolate.ppoly_from_spline":
        # the pieces are the knots' intervals that are not empty: where they begin is the function's second output
        var k = call.whole("k", 3)
        var n = places - k - 1
        var m = out_dims[1]
        var starts = r.keep_output(1, [m + 1])
        var g = r.gradient()
        ref p = r.backward
        x = p.values(x, call.in_ids[ix])
        var first = _interval(p, x, k, n, p.narrow(starts, 0, 0, m), m, False)
        var table = p.call(name, [x, _tiles(p, n, k + 1)], String("\"t\": {\"@input\": 0}, \"c\": {\"@input\": 1}, \"k\": ")
                           + String(k), [k + 1, m, k + 1])
        var picked = _Picked(p, first, m, n, k + 1, False)
        g = p.permute(p.reshape(g, [k + 1, m, p.shapes[g].count() // ((k + 1) * m)]), [1, 0, 2])
        var made = picked.back(p, p.permute(table, [1, 0, 2]), g)
        r.give(ic, p.reshape(p.fit(made, 0, c_dims[0]), c_dims))
        return True
    var g = r.gradient()
    ref p = r.backward
    x = p.values(x, call.in_ids[ix])
    if hermite:
        var n = places
        g = p.reshape(g, [4, n - 1, p.shapes[g].count() // (4 * (n - 1))])
        var axis = call.whole("axis", 0)
        if axis < 0:
            axis += len(c_dims)
        for e in range(2):  # small-loop(the values and the slopes)
            var i = ic if e == 0 else call.array("dydx")
            if r.wants(i):
                r.give(i, _axis_home(p, _hermite_back(p, x, n, g, e == 1), c_dims, axis))
        return True
    var k = c_dims[0]
    var m = c_dims[1]
    var curves = _count(c_dims, 2, len(c_dims))
    var bernstein = name.startswith("interpolate.bpoly") and name != "interpolate.bpoly_from_power_basis"
    if name.endswith("_integrate"):
        # the antiderivative at the two ends (periodic: at their places in the first period, then at the period's own ends,
        # as often as whole periods lie between them)
        var ends: List[Int] = [p.full([1], Float32(call.real("a", 0.0))), p.full([1], Float32(call.real("b", 0.0)))]
        var signs: List[Int] = [p.full([1], Float32(-1)), p.full([1], Float32(1))]
        if call.text("extrapolate", String("")) == "periodic":
            var low = p.narrow(x, 0, 0, 1)
            var high = p.narrow(x, 0, m, 1)
            var span = p.sub(high, low)
            var turns = List[Int]()
            for e in range(2):  # small-loop(the two ends)
                turns.append(p._unary(_OP_FLOOR, p.div(p.sub(ends[e], low), span)))
                ends[e] = p.sub(ends[e], p.mul(turns[e], span))
            ends.append(low)
            ends.append(high)
            signs.append(p.sub(turns[0], turns[1]))
            signs.append(p.sub(turns[1], turns[0]))
        var many = len(ends)
        var at = p.join(ends, 0)
        var c = _spread(p, p.reshape(_eye(p, k + 1), [k + 1, 1, k + 1]), [k + 1, m, k + 1])
        var powers = p.call(String("interpolate.ppoly"), [c, x, at],
                            String("\"c\": {\"@input\": 0}, \"x\": {\"@input\": 1}, \"xnew\": {\"@input\": 2}"), [many, k + 1])
        powers = p.mul(powers, p.reshape(p.join(signs, 0), [many, 1]))
        var rows = p.mul(p.reshape(powers, [many, k + 1, 1]), p.reshape(g, [1, 1, curves]))
        var laid = _add_at(p, [m, k + 1, curves], [_interval(p, x, 0, m, at, many, False)], [many], rows)
        var made = _integral_back(p, p.permute(laid, [1, 0, 2]), _widths(p, x, m), False)
        if bernstein:
            made = _by_piece(p, String("interpolate.ppoly_from_bernstein_basis"), x, k, m, k, String(""), made)
        r.give(ic, p.reshape(made, c_dims))
        return True
    g = p.reshape(g, [out_dims[0], m, curves])
    var steps = call.whole("nu", 1)
    var back = name.endswith("antiderivative")
    if back != (steps < 0) and (back or name.endswith("derivative")):
        var width = _widths(p, x, m)
        for _ in range(abs(steps)):  # small-loop(the orders of the antiderivative)
            g = _integral_back(p, g, width, bernstein)
        r.give(ic, p.reshape(g, c_dims))
        return True
    var more = String("")
    var which = name.copy()
    if name.endswith("derivative"):  # (a negative order of the antiderivative is this one)
        which = String("interpolate.") + ("bpoly" if bernstein else "ppoly") + "_derivative"
        more = String(", \"nu\": ") + String(abs(steps))
    r.give(ic, p.reshape(_by_piece(p, which, x, k, m, out_dims[0], more, g), c_dims))
    return True


# ================================================================================================ interpolate: splines, fits
def _ends_order(call: RuleCall, name: String, default: Int) -> Int:
    """The derivative that a condition at an end sets: 1 'clamped', 2 'natural', 0 for none; -1 for one no rule reads."""
    var k = call.at(name)
    if k < 0:
        return default
    var word = call.text(name, String("?"))
    if word == "clamped":
        return 1
    if word == "natural":
        return 2
    return 0 if word == "not-a-knot" else -1


def _splines(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """The calculus of splines, linear in the coefficients c, and the fits that are linear in the values y (the module's A
    FIT). The knots a fit answers do not hang on the values."""
    var name = call.name.copy()
    var fit = name.find("spline") >= 0
    if not _wants_only(call, r, [String("y") if fit else String("c")]):
        return False
    var which = 0 if name == "interpolate.cubic_spline" or name == "interpolate.splint" else 1
    if call.output != which:
        # the knots, the breakpoints, splint's integral of each B-spline and a smoothing parameter the caller gave. The one
        # make_smoothing_spline chooses itself (its fourth answer, lam=None) is a function of the values: no rule
        if name == "interpolate.make_smoothing_spline" and call.output == 3 and call.at("lam") < 0:
            return False
        r.zero_rest()  # (lane w927a: nothing was given and the backward was refused)
        return True
    var ic = call.array("y") if fit else call.array("c")
    var ix = call.array("x")
    var it = call.array("t")
    if ic < 0 or (fit and ix < 0) or (not fit and it < 0):
        return False
    if fit:
        return _fit(call, r, ic, ix, it)
    var c_dims = call.in_shapes[ic].dims()
    var held = c_dims[0]
    var k = call.whole("k", 3)
    var knots = call.in_shapes[it].count()
    var n = knots - k - 1
    var curves = _count(c_dims, 1, len(c_dims))
    if knots > _MOST_PLACES:
        return False
    var around = call.text("extrapolate", String("")) == "periodic"
    if name == "interpolate.insert" and (around or call.truth("per", False)):
        return _columns(call, r)
    r.refuse_answer(False, String("a bound lies outside, or the answer is not finite"))
    var t = r.keep_input(it)
    var g = r.gradient()
    ref p = r.backward
    t = p.values(t, call.in_ids[it])
    if name == "interpolate.splint":
        # the integral of each B-spline is an answer of the function itself (full_output)
        var settings = _settings(call, [String("full_output")]) + ", \"full_output\": true"
        var one = p.call(name, [t, p.full([n], Float32(0))], String("\"t\": {\"@input\": 0}, \"c\": {\"@input\": 1}") + settings,
                         List[Int]())
        var masses = p.fit(p.output(one, 1, [knots]), 0, held)
        r.give(ic, p.reshape(p.mul(p.reshape(masses, [held, 1]), p.reshape(g, [1, curves])), c_dims))
        return True
    var rows = call.out_shape.d[0]
    g = p.reshape(g, [rows, curves])
    var steps = call.whole("n", 1)
    var back = name == "interpolate.splantider"
    if name != "interpolate.insert" and back != (steps < 0):
        # step by step: coefficient i + 1 is the i-th plus c_i (t[i + k + 1] - t[i]) / (k + 1); the ones past the last repeat it
        steps = abs(steps)
        var last = n + steps
        if rows > last:
            var padding = p.sum(p.narrow(g, 0, last, rows - last), [0])
            g = p.add(p.narrow(g, 0, 0, last), p.pad(padding, 0, last - 1, 0))
        for left in range(steps):  # small-loop(the orders, the last one first)
            var order = k + steps - 1 - left
            var size = n + steps - 1 - left
            var wide = t  # the knots of that step: the first and the last once more for each step before it
            var more = steps - 1 - left
            if more > 0:
                var line = p.reshape(t, [knots, 1])
                wide = p.reshape(p.join([_spread(p, p.narrow(line, 0, 0, 1), [more, 1]), line,
                                         _spread(p, p.narrow(line, 0, knots - 1, 1), [more, 1])], 0), [knots + 2 * more])
            var width = p.sub(p.narrow(wide, 0, order + 1, size), p.narrow(wide, 0, 0, size))
            var tail = p.narrow(g, 0, 1, size)
            var shape = p.shapes[tail]
            var sums = p.node(_OP_CUMSUM, [tail], [0, 0, 1], List[Float32](), shape)
            g = p.mul(sums, p.scale(p.reshape(width, [size, 1]), Float32(1) / Float32(order + 1)))
        r.give(ic, p.reshape(p.fit(g, 0, held), c_dims))
        return True
    # a coefficient of the answer reads q neighbouring ones
    var into = name == "interpolate.insert"
    var q = (call.whole("m", 1) if into else abs(steps)) + 1
    var made = n + q - 1 if into else n - q + 1
    var settings = _settings(call, List[String]())
    if not into:
        settings = String(", \"k\": ") + String(k) + ", \"n\": " + String(q - 1)
    var one = p.call(String("interpolate.insert") if into else String("interpolate.splder"), [t, _tiles(p, n, q)],
                     String("\"t\": {\"@input\": 0}, \"c\": {\"@input\": 1}") + settings, [rows])
    var table = p.narrow(p.output(one, 1, [rows, q]), 0, 0, made)
    var first = _counting(p, made)
    if into:
        first = p.sub(first, p.number(first, Float32(q - 1)))
    var picked = _Picked(p, first, made, n, q, into)
    var sums = picked.back(p, p.reshape(table, [made, 1, q]), p.reshape(p.narrow(g, 0, 0, made), [made, 1, curves]))
    r.give(ic, p.reshape(p.fit(sums, 0, held), c_dims))
    return True


def _fit(call: RuleCall, mut r: RuleBuild, iy: Int, ix: Int, it: Int) raises -> Bool:
    """cubic_spline, make_interp_spline, make_lsq_spline and make_smoothing_spline in the values y."""
    var name = call.name.copy()
    var y_dims = call.in_shapes[iy].dims()
    var axis = call.whole("axis", 0)
    if axis < 0:
        axis += len(y_dims)
    if axis < 0 or axis >= len(y_dims) or y_dims[axis] > _MOST_PLACES // 8:
        return False
    var n = y_dims[axis]
    var curves = call.in_shapes[iy].count() // n
    var left = _ends_order(call, String("bc_type"), 0)
    var right = _ends_order(call, String("bc_type_end"), left)
    if left < 0 or right < 0:
        return False
    var cubic = name == "interpolate.cubic_spline"
    if cubic and (n < 4 or (left == 0) != (right == 0)):
        return _columns(call, r)  # (a chord, a parabola, one end without a condition: not make_interp_spline's knots)
    for j in range(len(call.array_keys)):  # small-loop(the node's array arguments)
        if call.array_keys[j].startswith("deriv_"):
            return False
    if name == "interpolate.make_smoothing_spline" and call.at("lam") < 0:
        return False
    r.refuse_answer(False, String("the answer is not finite"))
    var x = r.keep_input(ix)
    if cubic:
        var g = r.gradient()
        ref p = r.backward
        x = p.values(x, call.in_ids[ix])
        g = p.reshape(g, [4, n - 1, curves])
        # Hermite's pieces of the values and of the spline's slopes at the places, which are the derivative there of the spline
        # make_interp_spline puts through the values
        var count = n + (2 if left > 0 else 0)
        var ends = String("")
        if left > 0:
            ends = String(", \"bc_type\": \"") + ("clamped" if left == 1 else "natural") + "\", \"bc_type_end\": \""
            ends += String("clamped" if right == 1 else "natural") + "\""
        var t = _knots(p, x, n, 3, ends, count + 4)
        var through = _spline_back(p, t, 3, count, x, n, 1, _hermite_back(p, x, n, g, True))
        var made = p.add(_hermite_back(p, x, n, g, False), _fit_back(p, x, n, t, count, through, 3, left, right))
        r.give(iy, _axis_home(p, made, y_dims, axis))
        return True
    var count = call.out_shape.d[0]
    var k = 3 if name == "interpolate.make_smoothing_spline" else call.whole("k", 3)
    var t = r.keep_output(0, [count + k + 1])
    var iw = call.array("w")
    var w = r.keep_input(iw) if iw >= 0 else -1
    var g = r.gradient()
    ref p = r.backward
    x = p.values(x, call.in_ids[ix])
    if w >= 0:
        w = p.reshape(p.values(w, call.in_ids[iw]), [n, 1])
    g = p.reshape(g, [count, curves])
    var made: Int
    if name == "interpolate.make_interp_spline":
        made = g if k == 0 or (k == 1 and it < 0) else _fit_back(p, x, n, t, count, g, k, left, right)
    elif name == "interpolate.make_smoothing_spline":
        # c is the natural spline through the smoothed values f = (W + lam K)^-1 W y, K symmetric: f's gradient z gives
        # W (W + lam K)^-1 z, which is W times the smoothed values of z / W
        var z = _fit_back(p, x, n, t, count, g, 3, 2, 2)
        var args: List[Int] = [x, p.div(z, w) if w >= 0 else z]
        var members = String("\"x\": {\"@input\": 0}, \"y\": {\"@input\": 1}, \"lam\": ") + String(call.real("lam", 0.0))
        if w >= 0:
            args.append(p.reshape(w, [n]))
            members += ", \"w\": {\"@input\": 2}"
        var smoothed = p.call(name, args, members, [count + 4])
        made = _bspline(p, t, p.output(smoothed, 1, [count, curves]), x, 3, 0, False, [n, curves])
        if w >= 0:
            made = p.mul(made, w)
    else:
        # the normal equations A^T W^2 A z = g in their band, then W^2 A z
        var q = k + 1
        var picked = _Picked(p, _interval(p, t, k, count, x, n, False), n, count, q, False)
        var own = picked.weights(p, p.reshape(_bases(p, t, k, count, x, n, 0), [n, q]))
        if w >= 0:
            own = p.mul(own, w)
        var products = List[Int]()
        for e in range(q):  # small-loop(the band's diagonals)
            var pair = p.mul(p.narrow(own, 1, 0, q - e), p.narrow(own, 1, e, q - e))
            products.append(p.reshape(p.pad(pair, 1, 0, e), [n, q, 1]))
        var band = p.transpose(_add_at(p, [count, q], [picked.at], [n, q], p.join(products, 2)))
        var z = p.call(String("linalg.solveh_banded"), [band, g],
                       String("\"ab\": {\"@input\": 0}, \"b\": {\"@input\": 1}, \"lower\": true"), [count, curves])
        var around = _index(p, z, [picked.at], [n, q])
        made = p.reshape(p.matmul(p.reshape(own, [n, 1, q]), around), [n, curves])
        if w >= 0:
            made = p.mul(made, w)
    r.give(iy, _axis_home(p, made, y_dims, axis))
    return True


# ================================================================================================ interpolate: polynomials
def _polynomial(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """lagrange and pade."""
    if call.name == "interpolate.lagrange":
        # the coefficients are linear in w, one polynomial a call: the function at each unit vector. A step of the point x_i
        # is, to first order, a step -p'(x_i) of its value
        var ix = call.array("x")
        var iw = call.array("w")
        if ix < 0 or iw < 0:
            return False
        var n = call.in_shapes[ix].count()
        r.refuse_answer(False, String("the answer is not finite"))
        var x = r.keep_input(ix)
        var w = r.keep_input(iw) if r.wants(ix) else -1
        var g = r.gradient()
        ref p = r.backward
        x = p.reshape(p.values(x, call.in_ids[ix]), [n])
        var eye = _eye(p, n)
        var each = List[Int]()
        for i in range(n):  # small-loop(the points: past some 20 the answer has lost its digits)
            var made = p.call(call.name, [x, p.reshape(p.narrow(eye, 0, i, 1), [n])],
                              String("\"x\": {\"@input\": 0}, \"w\": {\"@input\": 1}"), [n])
            each.append(p.sum(p.mul(made, g), [0]))
        var dw = p.join(each, 0)
        r.give(iw, p.reshape(dw, call.in_shapes[iw].dims()))
        if r.wants(ix):
            var slope = p.call(String("interpolate.krogh_interpolate"), [x, p.reshape(p.values(w, call.in_ids[iw]), [n]), x],
                               String("\"xi\": {\"@input\": 0}, \"yi\": {\"@input\": 1}, \"x\": {\"@input\": 2}, \"der\": 1"), [n])
            r.give(ix, p.reshape(p.scale(p.mul(slope, dw), Float32(-1)), call.in_shapes[ix].dims()))
        return True
    # pade: with a_i = 0 for i < 0 and q_0 = 1, sum_j q_j a_(i - j) is p_i for i <= n and 0 for n < i <= n + m. With the
    # multipliers l of the last m equations, A^T l = the gradient that reaches q_1 .. q_m, the gradient of a_t is
    # sum_i v_i q_(i - t), v = (p's gradient, -l)
    var ia = call.array("an")
    if ia < 0:
        return False
    var length = call.in_shapes[ia].count()
    var m = call.whole("m", 0)
    var n = call.whole("n", length - 1 - m)
    var rows = n + m + 1
    if m == 0 and call.output == 1:
        r.give_zero(ia)  # (q is the number 1: lane w927a, nothing was given and the backward was refused)
        return True
    r.refuse_answer(False, String("the answer is not finite"))
    var a = r.keep_input(ia)
    var q = r.keep_answer() if call.output == 1 else r.keep_output(1, [m + 1])
    var g = r.gradient()
    ref p = r.backward
    a = p.narrow(p.reshape(p.values(a, call.in_ids[ia]), [length]), 0, 0, rows)
    q = p.flip(q, [0])
    g = p.flip(g, [0])
    var v = g
    if m > 0:
        var table = p.call(String("linalg.toeplitz"), [a, p.full([m + 1], Float32(0))],
                           String("\"c\": {\"@input\": 0}, \"r\": {\"@input\": 1}"), [rows, m + 1])
        var reached = p.reshape(g, [p.dim(g, 0), 1])
        if call.output == 0:
            reached = p.matmul(p.transpose(p.narrow(table, 0, 0, n + 1)), reached)
        var system = p.transpose(p.narrow(p.narrow(table, 0, n + 1, m), 1, 1, m))
        var l = p.call(String("linalg.solve"), [system, p.narrow(reached, 0, 1, m)],
                       String("\"a\": {\"@input\": 0}, \"b\": {\"@input\": 1}"), [m, 1])
        var tail = p.scale(p.reshape(l, [m]), Float32(-1))
        v = p.join([g if call.output == 0 else p.full([n + 1], Float32(0)), tail], 0)
    var made = p.conv2d(p.reshape(p.pad(v, 0, 0, m), [1, 1, 1, rows + m]), p.reshape(q, [1, 1, 1, m + 1]))
    r.give(ia, p.reshape(p.fit(p.reshape(made, [rows]), 0, length), call.in_shapes[ia].dims()))
    return True


# ================================================================================================ interpolate: surfaces
def _surface(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """bisplev, bivariate_spline_evaluate, sphere_bivariate_spline_evaluate: z = B_x C B_y^T over the grid of x and y, one axis
    after the other, or at pairs, a tensor spline of two axes; the place moved into the rectangle. A place outside takes the
    value at the edge: its own derivative is 0. bivariate_spline_integral: z = m_x C m_y^T, m the B-splines' integrals, an
    answer of interpolate.splint itself."""
    var sphere = call.name == "interpolate.sphere_bivariate_spline_evaluate"
    var paired = sphere or call.name == "interpolate.bivariate_spline_evaluate"
    var ic = call.array("c")
    var itx = call.array("tx")
    var ity = call.array("ty")
    if ic < 0 or itx < 0 or ity < 0 or r.wants(itx) or r.wants(ity):
        return False
    var degrees: List[Int] = [call.whole("kx", 3), call.whole("ky", 3)]
    var holds: List[Int] = [itx, ity]
    var counts = List[Int]()
    for e in range(2):  # small-loop(the two axes)
        counts.append(call.in_shapes[holds[e]].count() - degrees[e] - 1)
        if counts[e] < 1 or counts[e] > _MOST_PLACES:
            return False
    var held = counts[0] * counts[1]
    r.refuse_answer(False, String("the answer is not finite"))
    if call.name == "interpolate.bivariate_spline_integral":
        var knots: List[Int] = [r.keep_input(itx), r.keep_input(ity)]
        var g = r.gradient()
        ref p = r.backward
        var masses = List[Int]()
        for e in range(2):  # small-loop(the two axes)
            var size = call.in_shapes[holds[e]].count()
            var side = String("x") if e == 0 else String("y")
            var ends = String(", \"a\": ") + String(call.real(side + "a", 0.0)) + ", \"b\": "
            ends += String(call.real(side + "b", 0.0)) + ", \"full_output\": true, \"extrapolate\": false"
            var one = p.call(String("interpolate.splint"), [p.values(knots[e], call.in_ids[holds[e]]),
                                                            p.full([counts[e]], Float32(0))],
                             String("\"t\": {\"@input\": 0}, \"c\": {\"@input\": 1}, \"k\": ") + String(degrees[e]) + ends,
                             List[Int]())
            masses.append(p.narrow(p.output(one, 1, [size]), 0, 0, counts[e]))
        var made = p.mul(p.reshape(masses[0], [counts[0], 1]), p.reshape(masses[1], [1, counts[1]]))
        made = p.mul(made, p.reshape(g, [1, 1]))
        r.give(ic, p.reshape(p.fit(p.reshape(made, [held]), 0, call.in_shapes[ic].count()), call.in_shapes[ic].dims()))
        return True
    var ix = call.array("thetai") if sphere else (call.array("xi") if paired else call.array("x"))
    var iy = call.array("phii") if sphere else (call.array("yi") if paired else call.array("y"))
    if ix < 0 or iy < 0:
        return False
    var on_grid = not paired or call.truth("grid", True)
    var in_places = r.wants(ix) or r.wants(iy)
    var c = r.keep_input(ic) if in_places else -1
    var places: List[Int] = [r.keep_input(ix), r.keep_input(iy)]
    var knots: List[Int] = [r.keep_input(itx), r.keep_input(ity)]
    var g = r.gradient()
    ref p = r.backward
    var orders: List[Int] = [call.whole(String("dtheta") if sphere else String("dx"), 0),
                             call.whole(String("dphi") if sphere else String("dy"), 0)]
    var inputs: List[Int] = [ix, iy]
    var outsides = List[Int]()
    var numbers = List[Int]()
    for e in range(2):  # small-loop(the two coordinates): the knots, the places moved inside
        var n = call.in_shapes[holds[e]].count()
        knots[e] = p.reshape(p.values(knots[e], call.in_ids[holds[e]]), [n])
        var at = p.values(places[e], call.in_ids[inputs[e]])
        if not on_grid:
            at = _spread(p, at, call.out_shape.dims())
        var m = p.shapes[at].count()
        at = p.reshape(at, [m])
        var low = p.narrow(knots[e], 0, degrees[e], 1)
        var high = p.narrow(knots[e], 0, counts[e], 1)
        places[e] = p._binary(_OP_MINIMUM, p._binary(_OP_MAXIMUM, at, low), high)
        outsides.append(p.add(p.compare(RULE_LT, at, low), p.compare(RULE_GT, at, high)))
        numbers.append(m)
    if c >= 0:
        c = p.reshape(p.values(c, call.in_ids[ic]), [call.in_shapes[ic].count()])
        c = p.reshape(p.fit(c, 0, held), [counts[0], counts[1]])
    if on_grid:
        g = p.reshape(g, [numbers[0], numbers[1]])
        if r.wants(ic):
            var made = _spline_back(p, knots[1], degrees[1], counts[1], places[1], numbers[1], orders[1], p.transpose(g))
            made = _spline_back(p, knots[0], degrees[0], counts[0], places[0], numbers[0], orders[0], p.transpose(made))
            made = p.fit(p.reshape(made, [held]), 0, call.in_shapes[ic].count())
            r.give(ic, p.reshape(made, call.in_shapes[ic].dims()))
        for e in range(2):  # small-loop(the two coordinates)
            if orders[e] >= degrees[e]:
                r.give_zero(inputs[e])  # (constant pieces: lane w927a, it was refused by its name)
                continue
            if not r.wants(inputs[e]):
                continue
            # the curves of the other axis at its places, then this axis' next derivative
            var o = 1 - e
            var lines = _bspline(p, knots[o], p.transpose(c) if e == 0 else c, places[o], degrees[o], orders[o], False,
                                 [numbers[o], counts[e]])
            var slope = _bspline(p, knots[e], p.transpose(lines), places[e], degrees[e], orders[e] + 1, False,
                                 [numbers[e], numbers[o]])
            var part = p.sum(p.mul(slope, g if e == 0 else p.transpose(g)), [1])
            part = p.pick(outsides[e], p.full([1], Float32(0)), p.reshape(part, [numbers[e]]))
            r.give(inputs[e], p.reshape(part, call.in_shapes[inputs[e]].dims()))
        return True
    var m = numbers[0]
    g = p.reshape(g, [m, 1])
    var both = p.join([p.reshape(places[0], [m, 1]), p.reshape(places[1], [m, 1])], 1)
    if r.wants(ic):
        var made = _tensor_back(p, knots, degrees, counts, both, m, orders, g)
        made = p.fit(p.reshape(made, [held]), 0, call.in_shapes[ic].count())
        r.give(ic, p.reshape(made, call.in_shapes[ic].dims()))
    for e in range(2):  # small-loop(the two coordinates)
        if orders[e] >= degrees[e]:
            r.give_zero(inputs[e])  # (constant pieces, as on the grid)
            continue
        if not r.wants(inputs[e]):
            continue
        var next = orders.copy()
        next[e] += 1
        var slope = _tensor_values(p, knots, c, degrees, both, next, [m])
        slope = p.pick(outsides[e], p.full([1], Float32(0)), slope)
        r.give(inputs[e], p.reshape(p.mul(slope, p.reshape(g, [m])), call.out_shape.dims()))
    return True


# ================================================================================================ interpolate: tensor grids
def _listed(name: String, first: Int, count: Int) -> String:
    """The JSON member that names inputs first .. first + count - 1 as the items of list argument `name`."""
    var text = String("\"") + name + "\": ["
    for k in range(count):  # small-loop(the axes)
        text += (String(", ") if k > 0 else String("")) + "{\"@input\": " + String(first + k) + "}"
    return text + "]"


def _whole_text(values: List[Int]) -> String:
    var text = String("{\"@array\": [")
    for k in range(len(values)):  # small-loop(the axes)
        text += (String(", ") if k > 0 else String("")) + String(values[k])
    return text + "]}"


def _tensor_values(mut p: RuleProgram, knots: List[Int], c: Int, degrees: List[Int], at: Int, orders: List[Int],
                   dims: List[Int]) raises -> Int:
    """interpolate.ndbspline over the knots of each axis at the places (m, axes), its end pieces going on outside."""
    var args = knots.copy()
    var many = len(knots)
    args.append(c)
    args.append(at)
    return p.call(String("interpolate.ndbspline"), args,
                  _listed(String("t"), 0, many) + ", \"c\": {\"@input\": " + String(many) + "}, \"xi\": {\"@input\": "
                  + String(many + 1) + "}, \"k\": " + _whole_text(degrees) + ", \"nu\": " + _whole_text(orders)
                  + ", \"extrapolate\": true", dims)


def _tensor_tiles(mut p: RuleProgram, sizes: List[Int], widths: List[Int]) raises -> Int:
    """(n0, n1, .., q0 q1 ..): the products of the axes' `_tiles`."""
    var made = _tiles(p, sizes[0], widths[0])
    for d in range(1, len(sizes)):  # small-loop(the axes)
        var n = p.dim(made, 0)
        var q = p.dim(made, 1)
        var next = _tiles(p, sizes[d], widths[d])
        made = p.mul(p.reshape(made, [n, 1, q, 1]), p.reshape(next, [1, sizes[d], 1, widths[d]]))
        made = p.reshape(made, [n * sizes[d], q * widths[d]])
    var dims = sizes.copy()
    dims.append(p.dim(made, 1))
    return p.reshape(made, dims)


def _tensor_back(mut p: RuleProgram, knots: List[Int], degrees: List[Int], sizes: List[Int], at: Int, m: Int,
                 orders: List[Int], g: Int) raises -> Int:
    """(sizes.., curves): the gradient of the coefficients of a tensor spline read at the places (m, axes), g (m, curves). Each
    place reads the product of k + 1 neighbours an axis, and its table over `_tensor_tiles` is the function itself."""
    var many = len(sizes)
    var widths = List[Int]()
    var count = 1
    for d in range(many):  # small-loop(the axes)
        widths.append(degrees[d] + 1)
        count *= widths[d]
    var table = _tensor_values(p, knots, _tensor_tiles(p, sizes, widths), degrees, at, orders, [m, count])
    var spots = List[Int]()
    for d in range(many):  # small-loop(the axes): the axis in front picks its neighbours and goes to the end
        var line = p.reshape(p.narrow(at, 1, d, 1), [m])
        var picked = _Picked(p, _interval(p, knots[d], degrees[d], sizes[d], line, m, False), m, sizes[d], widths[d], False)
        spots.append(picked.at)
        var turned = p.matmul(picked.pick, p.reshape(table, [m, widths[d], count // widths[d]]))
        table = p.reshape(p.permute(turned, [0, 2, 1]), [m, count])
    return _product_back(p, sizes, spots, table, g, m)


def _tensor(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """interpn, ndbspline and ndppoly. A form whose axes or places are not one array each takes the columns."""
    var name = call.name.copy()
    var grid = name == "interpolate.interpn"
    var spline = name == "interpolate.ndbspline"
    var places = String("xnew") if name == "interpolate.ndppoly" else String("xi")
    var values = String("values") if grid else String("c")
    if not _wants_only(call, r, [places, values]):
        return False
    var axes = _entries(call, String("points") if grid else (String("t") if spline else String("x")))
    var spots = _entries(call, places)
    var jc = _entry(call, values)
    if jc < 0 or len(axes) < 1 or len(spots) < 1:
        return False
    var ix = call.array_inputs[spots[0]]
    var ic = call.array_inputs[jc]
    var c_dims = call.in_shapes[ic].dims()
    var many = len(axes)
    var plain = len(spots) == 1 and many <= 5
    for d in range(many):  # small-loop(the axes)
        plain = plain and call.in_shapes[call.array_inputs[axes[d]]].ndim == 1
    var lead = many * (2 if name == "interpolate.ndppoly" else 1)
    if len(c_dims) < lead:
        return False
    if grid:
        return _grid(call, r, axes, ix, jc) if plain else (not r.wants(ix) and _columns(call, r))
    var fixed = _entry(call, String("nu")) < 0  # (an order an axis is an array: its numbers are not read here)
    if not plain or call.in_shapes[ix].count() % many != 0:
        return not r.wants(ix) and _columns(call, r)
    r.refuse_answer(False, String("a place of evaluation lies outside, or the answer is not finite"))
    var kept = _keep_others(r, call, -1)
    var g = r.gradient()
    if r.wants(ix):
        if not fixed:
            return False
        if not _slope_in_place(call, r, kept, g, spots[0], jc):
            return False
    if not r.wants(ic):
        return True
    ref p = r.backward
    var m = call.in_shapes[ix].count() // many
    var at = p.reshape(p.values(kept[spots[0]], call.in_ids[ix]), [m, many])
    var curves = _count(c_dims, lead, len(c_dims))
    g = p.reshape(g, [m, curves])
    var lines = List[Int]()
    var sizes = List[Int]()
    var degrees = List[Int]()
    for d in range(many):  # small-loop(the axes)
        var i = call.array_inputs[axes[d]]
        lines.append(p.values(kept[axes[d]], call.in_ids[i]))
        sizes.append(c_dims[d + lead - many])
        degrees.append(call.in_shapes[i].count() - sizes[d] - 1 if spline else 0)  # (k is an array too)
        if degrees[d] < 0 or sizes[d] > _MOST_PLACES:
            return False
    var shape = call.out_shape.dims()
    for _ in range(len(c_dims) - lead):  # small-loop(the values' own axes)
        _ = shape.pop()
    var arrays = kept.copy()
    arrays[spots[0]] = p.reshape(at, call.in_shapes[ix].dims())
    if spline:
        # the function itself on the tiles, with the orders the call was given
        var widths = List[Int]()
        var count = 1
        for d in range(many):  # small-loop(the axes)
            widths.append(degrees[d] + 1)
            count *= widths[d]
        arrays[jc] = _tensor_tiles(p, sizes, widths)
        shape.append(count)
        var table = p.reshape(_again(p, call, name, arrays, _settings(call, List[String]()), shape), [m, count])
        var found = List[Int]()
        for d in range(many):  # small-loop(as in `_tensor_back`)
            var line = p.reshape(p.narrow(at, 1, d, 1), [m])
            var picked = _Picked(p, _interval(p, lines[d], degrees[d], sizes[d], line, m, False), m, sizes[d], widths[d], False)
            found.append(picked.at)
            var turned = p.matmul(picked.pick, p.reshape(table, [m, widths[d], count // widths[d]]))
            table = p.reshape(p.permute(turned, [0, 2, 1]), [m, count])
        r.give(ic, p.reshape(_product_back(p, sizes, found, table, g, m), c_dims))
        return True
    # ndppoly: each place reads all the powers of one piece
    var powers = _count(c_dims, 0, many)
    var one = List[Int]()
    var whole = List[Int]()
    for d in range(2 * many):  # small-loop(the axes)
        one.append(c_dims[d] if d < many else 1)
        whole.append(c_dims[d])
    one.append(powers)
    whole.append(powers)
    arrays[jc] = _spread(p, p.reshape(_eye(p, powers), one), whole)
    shape.append(powers)
    var table = p.reshape(_again(p, call, name, arrays, _settings(call, List[String]()), shape), [m, powers])
    var found = List[Int]()
    for d in range(many):  # small-loop(the axes)
        found.append(_interval(p, lines[d], 0, sizes[d], p.reshape(p.narrow(at, 1, d, 1), [m]), m, False))
    var rows = p.reshape(p.mul(p.reshape(table, [m, powers, 1]), p.reshape(g, [m, 1, curves])), [m, powers * curves])
    var laid = sizes.copy()
    laid.append(powers * curves)
    var pieces = _count(sizes, 0, many)
    var made = p.reshape(_add_at(p, laid, found, [m], rows), [pieces, powers, curves])
    r.give(ic, p.reshape(p.permute(made, [1, 0, 2]), c_dims))
    return True


def _grid(call: RuleCall, mut r: RuleBuild, axes: List[Int], ix: Int, jc: Int) raises -> Bool:
    """interpn on axes given one by one at places given as one array: the tensor spline of the method's degree, whose
    coefficients are fitted along each axis ('linear', 'slinear': the values themselves). An axis may descend: with its points
    and the places times the sign of its first step it ascends, and nothing else changes. 'nearest': each answer is one of the
    values, and does not move with its place. 'pchip': the slope in the place on one axis alone (pchip_interpolate's)."""
    var ic = call.array_inputs[jc]
    var c_dims = call.in_shapes[ic].dims()
    var many = len(axes)
    var method = call.text("method", String("linear"))
    var k = 1
    if method == "cubic" or method == "splinef2d":
        k = 3
    elif method == "quintic":
        k = 5
    elif method == "nearest" or method == "pchip":
        k = 0
    var sizes = List[Int]()
    for d in range(many):  # small-loop(the axes)
        sizes.append(c_dims[d])
        if sizes[d] > _MOST_PLACES or sizes[d] < 2:
            return not r.wants(ix) and _columns(call, r)
    if call.in_shapes[ix].count() % many != 0 or (method == "pchip" and (many > 1 or r.wants(ic))):
        return False
    r.refuse_answer(False, String("a place lies outside, or the answer is not finite"))
    var kept = _keep_others(r, call, -1)
    var g = r.gradient()
    ref p = r.backward
    var m = call.in_shapes[ix].count() // many
    var curves = _count(c_dims, many, len(c_dims))
    g = p.reshape(g, [m, curves])
    var at = p.reshape(p.values(kept[_entry(call, String("xi"))], call.in_ids[ix]), [m, many])
    var goes_on = call.named("fill_value") and call.at("fill_value") < 0  # (fill_value=None: the end pieces)
    var inside = p.full([m, 1], Float32(1))
    var signs = List[Int]()
    var points = List[Int]()
    var spots = List[Int]()
    for d in range(many):  # small-loop(the axes)
        var i = call.array_inputs[axes[d]]
        var own = p.values(kept[axes[d]], call.in_ids[i])
        var sign = p.sign(p.sub(p.narrow(own, 0, 1, 1), p.narrow(own, 0, 0, 1)))
        own = p.mul(own, sign)
        var spot = p.mul(p.narrow(at, 1, d, 1), sign)
        if not goes_on:
            inside = p.mul(inside, p.mul(p.compare(RULE_GE, spot, p.narrow(own, 0, 0, 1)),
                                         p.compare(RULE_LE, spot, p.narrow(own, 0, sizes[d] - 1, 1))))
        signs.append(sign)
        points.append(own)
        spots.append(spot)
    g = p.mul(g, inside)
    var c = p.values(kept[jc], call.in_ids[ic]) if r.wants(ix) else -1
    if method == "pchip":
        var slope_dims: List[Int] = [m]
        if len(c_dims) != 1:
            slope_dims.append(curves)
        var slope = p.call(String("interpolate.pchip_interpolate"), [points[0], c, p.reshape(spots[0], [m])],
                           String("\"xi\": {\"@input\": 0}, \"yi\": {\"@input\": 1}, \"x\": {\"@input\": 2}, \"der\": 1"),
                           slope_dims)
        if len(c_dims) > 2:
            return False
        var part = p.mul(p.sum(p.mul(p.reshape(slope, [m, curves]), g), [1]), p.reshape(signs[0], [1, 1]))
        r.give(ix, p.reshape(part, call.in_shapes[ix].dims()))
        return True
    if k == 0:
        if not r.wants(ic):
            r.give_zero(ix)  # (a piece of degree 0 does not move with its place)
            return True
        r.give_zero(ix)  # (as above, beside the values' own gradient: lane w927a, it was refused by its name)
        var found = List[Int]()
        for d in range(many):  # small-loop(the axes): which place of the axis the function takes, by itself
            # (the axis as it was given: between two points the function takes the lower one)
            var axis = p.values(kept[axes[d]], call.in_ids[call.array_inputs[axes[d]]])
            var one = p.call(call.name, [axis, _counting(p, sizes[d]), p.narrow(at, 1, d, 1)],
                             String("\"points\": [{\"@input\": 0}], \"values\": {\"@input\": 1}, \"xi\": {\"@input\": 2}, ")
                             + "\"method\": \"nearest\", \"bounds_error\": false, \"fill_value\": null", [m])
            found.append(one)
        var dims = sizes.copy()
        dims.append(curves)
        r.give(ic, p.reshape(_add_at(p, dims, found, [m], g), c_dims))
        return True
    var degrees = List[Int](length=many, fill=k)
    var orders = List[Int](length=many, fill=0)
    var knots = List[Int]()
    for d in range(many):  # small-loop(the axes)
        knots.append(_knots(p, points[d], sizes[d], k, String(""), sizes[d] + k + 1))
    var where = p.join(spots, 1)
    if r.wants(ic):
        var made = _tensor_back(p, knots, degrees, sizes, where, m, orders, g)
        var dims = p.dims(made)
        if k > 1:
            for d in range(many):  # small-loop(the axes)
                var lines = _axis_front(p, made, d)
                made = _axis_home(p, _fit_back(p, points[d], sizes[d], knots[d], sizes[d], lines, k, 0, 0), dims, d)
        r.give(ic, p.reshape(made, c_dims))
    if r.wants(ix):
        var dims = sizes.copy()
        dims.append(curves)
        c = p.reshape(c, dims)
        if k > 1:
            for d in range(many):  # small-loop(the axes)
                var lines = _axis_front(p, c, d)
                var fitted = p.call(String("interpolate.make_interp_spline"), [points[d], lines],
                                    String("\"x\": {\"@input\": 0}, \"y\": {\"@input\": 1}, \"k\": ") + String(k),
                                    [sizes[d] + k + 1])
                c = _axis_home(p, p.output(fitted, 1, [sizes[d], p.dim(lines, 1)]), dims, d)
        var parts = List[Int]()
        for d in range(many):  # small-loop(the axes)
            var next = orders.copy()
            next[d] = 1
            var slope = _tensor_values(p, knots, c, degrees, where, next, [m, curves])
            parts.append(p.mul(p.sum(p.mul(slope, g), [1]), p.reshape(signs[d], [1, 1])))
        r.give(ix, p.reshape(p.join(parts, 1), call.in_shapes[ix].dims()))
    return True


# ================================================================================================ interpolate: scattered points
def _scattered(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """griddata, linear_nd_interpolator, nearest_nd_interpolator and (lane w1026) clough_tocher_2d_interpolator in its
    places. Lane w1026: the simplex of a place and its weights are the library's own answer, in two to ten dimensions
    (interpolate.linear_nd_weights, lane w992); before, the plane's triangles were found by giving linear_nd_interpolator a
    triangulation taken apart (five calls and a table of six numbers a triangle), and above the plane there was none."""
    var name = call.name.copy()
    var nearest = name == "interpolate.nearest_nd_interpolator"
    var surface = name == "interpolate.clough_tocher_2d_interpolator"
    var values = String("y") if nearest else String("values")
    # (the Clough-Tocher surface's slopes at the points are found step by step, to a tolerance: no rule in its values)
    var served: List[String] = [String("xi")]
    if not surface:
        served.append(values.copy())
    if not _wants_only(call, r, served):
        return False
    var jp = _entry(call, String("x") if nearest else String("points"))
    var jv = _entry(call, values)
    var spots = _entries(call, String("xi"))
    if jp < 0 or jv < 0 or len(spots) < 1:
        return False
    var iv = call.array_inputs[jv]
    var ix = call.array_inputs[spots[0]]
    var shape = call.in_shapes[call.array_inputs[jp]]
    var plane = shape.d[shape.ndim - 1] if shape.ndim > 1 else 1
    var n = shape.count() // plane
    if n > _MOST_PLACES // 8:
        return False
    var method = String("linear")
    if nearest:
        method = String("nearest")
    elif name == "interpolate.griddata":
        method = call.text("method", String("linear"))
    if name == "interpolate.griddata" and plane == 1:
        if len(spots) > 1:
            return False
        return _line(call, r, jp, jv, spots[0], 0 if method == "nearest" else (1 if method == "linear" else 3), 0)
    var v_dims = call.in_shapes[iv].dims()
    var curves = _count(v_dims, 1, len(v_dims))
    var asked = call.out_shape.dims()
    for _ in range(len(v_dims) - 1):  # small-loop(the values' own axes)
        _ = asked.pop()
    var m = _count(asked, 0, len(asked))
    if method == "nearest":
        r.refuse_answer(False, String("no point lies within the bound, or the answer is not finite"))
        var kept = _keep_others(r, call, -1)
        var g = r.gradient()
        if r.wants(iv):
            var made = _held_back(call, r.backward, kept, jv, -1, n, asked, r.backward.reshape(g, [m, curves]))
            r.give(iv, r.backward.reshape(made, v_dims))
        for s in range(len(spots)):  # small-loop(the places: one array, or one a coordinate)
            r.give_zero(call.array_inputs[spots[s]])  # (an answer does not move with its place)
        return True
    var any_place = False
    for s in range(len(spots)):  # small-loop(the places: one array, or one a coordinate)
        any_place = any_place or r.wants(call.array_inputs[spots[s]])
    var rescale = String(", \"rescale\": ") + ("true" if call.truth("rescale", False) else "false")
    var options = String("")
    if call.at("simplex_tolerance") >= 0:
        options = String(", \"simplex_tolerance\": ") + String(call.real("simplex_tolerance", 1.0))
    if surface or (method == "cubic" and plane == 2):
        # THE CLOUGH-TOCHER SURFACE IN ITS PLACES (lane w1026): the function's own derivatives along the two coordinates
        # (gradient=True: a last axis of 2 behind the answer's, 0 outside the hull), times g, summed over the values' own
        # axes. griddata's 'cubic' in the plane is that surface, of its points, values, rescale and simplex_tolerance. The
        # values of griddata go by the columns; the surface's own have no rule (above)
        if not any_place:
            return not surface and _columns(call, r)
        if len(spots) > 1 or (surface and call.truth("gradient", False)):
            return False
        r.refuse_answer(False, String("a place lies outside the points' hull, or the answer is not finite"))
        var kept = _keep_others(r, call, -1)
        var g = r.gradient()
        var slope_dims = call.out_shape.dims()
        slope_dims.append(2)
        var slopes: Int
        if surface:
            var skipped: List[String] = [String("gradient"), String("fill_value")]
            var arrays = kept.copy()
            var jf = _entry(call, String("fill_value"))
            if jf >= 0:
                arrays[jf] = -1  # (what fills the answer outside the hull moves with no place)
            slopes = _again(r.backward, call, name, arrays, _settings(call, skipped) + ", \"gradient\": true", slope_dims)
        else:
            slopes = r.backward.call(String("interpolate.clough_tocher_2d_interpolator"),
                                     [kept[jp], kept[jv], kept[spots[0]]],
                                     String("\"points\": {\"@input\": 0}, \"values\": {\"@input\": 1}, \"xi\": {\"@input\": 2}, ")
                                     + "\"gradient\": true" + rescale + options, slope_dims)
        var weighed = r.backward.mul(r.backward.reshape(slopes, [m, curves, 2]), r.backward.reshape(g, [m, curves, 1]))
        r.give(ix, r.backward.reshape(r.backward.sum(weighed, [1]), call.in_shapes[ix].dims()))
        if r.wants(iv):
            return _column_terms(call, r, kept, g, _column_row(name))
        return True
    if method != "linear" or plane < 2 or plane > 10:
        return not any_place and _columns(call, r)
    # THE SIMPLEX OF EACH PLACE AND ITS WEIGHTS (lane w1026), as the function itself finds them
    # (interpolate.linear_nd_weights: the rows of the plane + 1 corners, -1 outside the hull, the weights there, 0 outside,
    # and their derivatives along the coordinates, constant in a simplex): the value is the sum of the data at the corners
    # times the weights, so the values' gradient is g times the weights, added at the corners, and a place's is the sum
    # over the corners of the weights' derivatives times the data there. One call, the memory of the answer times plane + 1
    r.refuse_answer(False, String("a place lies outside the points' hull, or the answer is not finite"))
    var kept = _keep_others(r, call, -1)
    var g = r.gradient()
    ref p = r.backward
    g = p.reshape(g, [m, curves])
    var around = plane + 1
    var args: List[Int] = [kept[jp]]
    var members = String("\"points\": {\"@input\": 0}, \"xi\": ")
    if len(spots) > 1:
        members += "["
    for s in range(len(spots)):  # small-loop(as above)
        members += (String(", ") if s > 0 else String("")) + "{\"@input\": " + String(len(args)) + "}"
        args.append(kept[spots[s]])
    if len(spots) > 1:
        members += "]"
    var js = _entry(call, String("simplices"))
    var jn = _entry(call, String("neighbors"))
    if js >= 0 and jn >= 0:
        members += ", \"simplices\": {\"@input\": " + String(len(args)) + "}"
        args.append(kept[js])
        members += ", \"neighbors\": {\"@input\": " + String(len(args)) + "}"
        args.append(kept[jn])
    members += rescale + options
    if any_place:
        members += ", \"gradient\": true"
    var corner_dims = asked.copy()
    corner_dims.append(around)
    var found = p.call(String("interpolate.linear_nd_weights"), args, members, corner_dims)
    var weights = p.reshape(p.output(found, 1, corner_dims), [m, around])
    # the corners as float places; a place outside the hull (-1, weights and derivatives 0) adds its zeros at row 0
    var corners = p.reshape(p.values(found, True), [m, around])
    corners = p._binary(_OP_MAXIMUM, corners, p.number(corners, Float32(0)))
    if r.wants(iv):
        var rows = p.mul(p.reshape(weights, [m, around, 1]), p.reshape(g, [m, 1, curves]))
        r.give(iv, p.reshape(_add_at(p, [n, curves], [corners], [m, around], rows), v_dims))
    if any_place:
        # the data at the corners, the curves weighed by g one curve: (m, corners, 1)
        var table = p.reshape(p.values(kept[jv], call.in_ids[iv]), [n, curves])
        var heights = p.sum(p.mul(_index(p, table, [corners], [m, around]), p.reshape(g, [m, 1, curves])), [2])
        var slope_dims = corner_dims.copy()
        slope_dims.append(plane)
        var slopes = p.reshape(p.output(found, 2, slope_dims), [m, around, plane])
        var moved = p.sum(p.mul(slopes, heights), [1])  # (m, 1, plane)
        if len(spots) == 1:
            r.give(ix, p.reshape(moved, call.in_shapes[ix].dims()))
        else:
            for d in range(len(spots)):  # small-loop(one array a coordinate, each repeated to the places asked for)
                r.give(call.array_inputs[spots[d]], p.reshape(p.narrow(moved, 2, d, 1), asked))
    return True
