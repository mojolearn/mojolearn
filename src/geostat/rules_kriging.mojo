# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""KRIGING, IN THE DATA AND IN THE POINTS ASKED FOR (lane w1249, 2026-12-31; docs/plans/SCIENTIFIC_COMPOSITION.md part (f)), answered by
covariance/rule_rows_estimators.mojo: execute of SimpleKriging, OrdinaryKriging, UniversalKriging and OrdinaryKriging3D as the system it
solves. g(h) is the variogram at the distance h (0 at h = 0), G between the data points, g between the data and a target:

  ordinary, universal   [[G, F], [F', 0]] w = [g; f],  F the drifts' columns (1; with regional_linear the coordinates too)
                        estimate w' z, variance w' [g; f]
  simple                C = sill - G, c = sill - g:  mean + c C^-1 (z - mean),  sill - c C^-1 c'

The gradient passes in xpoints, ypoints and zpoints given as tensors, and through fit(X, y) in the values y (which the estimate is linear
in) and in the coordinates X. The variogram's parameters are the state's numbers.
REFUSED, in words: a variogram the fit estimated from data that require a gradient (give variogram_parameters), anisotropy, geographic
coordinates, pseudo_inv, a moving window (n_closest_points), a mask, a drift but regional_linear; more than 511 data points; and,
in the coordinates, a point asked for that lies on a data point (`_corner`), and two data points on one place.

CARE: once per node, output and set of shapes; the solve is over the data points, one for all the targets. State: none. Unsafe memory
operations: none."""
from autograd.function_rule_apart import apart_table
from autograd.function_rule_kit import RuleCall, RULE_NE
from autograd.function_rule_state import RuleStatement, stated_checked
from autograd.function_rule_steps import _spread
from autograd.member_family import MEMBER_FIT_ROWS, MEMBER_FIT_TARGET, member_fit_tensors
from core.json_schema_value import json_number_value
from core.native_json_value import (
    JsonDoc, JSON_ARRAY, JSON_NULL, JSON_NUMBER, json_count, json_item, json_kind, json_member, json_parse, json_string_is,
)

comptime _MOST_ROWS = 511
comptime _MOST_VALUES = 67108864
comptime _MOST_POINTS = 256


def _axes_of(call: RuleCall) -> Int:
    return 3 if call.name.startswith("OrdinaryKriging3D.") else 2


def kriged_reads(call: RuleCall, mut names: List[String], mut dims: List[List[Int]]) raises -> Bool:
    """The variogram's parameters, and the data where no tensor holds them; False: no rule for these arguments."""
    var tensors = member_fit_tensors(call.whole("@fit", 0))
    var n = call.whole("#X_ADJUSTED", 0)
    var d = _axes_of(call)
    if call.output > 1 or n < 2 or n > _MOST_ROWS or call.whole("#variogram_model_parameters", 0) != 3:
        return False
    if d == 3 and (call.real("anisotropy_scaling_y", 1.0) != 1.0 or call.real("anisotropy_scaling_z", 1.0) != 1.0
                   or call.real("anisotropy_angle_x", 0.0) != 0.0 or call.real("anisotropy_angle_y", 0.0) != 0.0
                   or call.real("anisotropy_angle_z", 0.0) != 0.0):
        return False
    if (call.real("anisotropy_scaling", 1.0) != 1.0 or call.real("anisotropy_angle", 0.0) != 0.0 or call.truth("pseudo_inv", False)
            or call.text("coordinates_type", String("euclidean")) != "euclidean"):
        return False
    if tensors > 0 and call.at("variogram_parameters") < 0:
        return False
    names.append(String("variogram_model_parameters"))
    dims.append([3])
    if tensors == 0:
        var held: List[String] = [String("X_ADJUSTED"), String("Y_ADJUSTED"), String("Z_ADJUSTED")]
        for k in range(d):  # small-loop(the axes)
            names.append(held[k].copy())
            dims.append([n, 1])
        names.append(String("VALUES") if d == 3 else String("Z"))
        dims.append([n, 1])
    return True


def _points(call: RuleCall, mut s: RuleStatement, doc: JsonDoc, root: Int, name: String) raises -> Int:
    """The line of coordinates `name`: a tensor, or the numbers of the call. -1: neither."""
    var given = s.arg(name)
    if given >= 0:
        return s.p.line(given)
    var at = json_member(doc, root, name)
    if at >= 0 and json_kind(doc, at) != JSON_ARRAY:
        at = json_member(doc, at, String("@array"))
    if at < 0 or json_kind(doc, at) != JSON_ARRAY or json_count(doc, at) < 1 or json_count(doc, at) > _MOST_POINTS:
        return -1
    var parts = List[Int]()
    for k in range(json_count(doc, at)):  # small-loop(the targets written in the call: at most 256, once per binding)
        var one = json_item(doc, at, k)
        if json_kind(doc, one) != JSON_NUMBER:
            return -1
        parts.append(s.constant(json_number_value(doc.text[one].copy())))
    return s.p.join(parts, 0) if len(parts) > 1 else parts[0]


def _smoothness(call: RuleCall) -> Float64:
    """The Matern model's nu, the fourth of the parameters given; 1.5 where they are three."""
    var at = call.at("variogram_parameters")
    return call.values[at].numbers[3] if at >= 0 and len(call.values[at].numbers) == 4 else 1.5


def _corner(call: RuleCall) -> String:
    """1 where g has a slope or a jump (the nugget c) at the distance 0, over the names of `_semivariance`: there the estimate has a
    corner at a data point, or leaps to its value. g starts flat in the Gaussian model, Matern's above nu = 1 and h^r above r = 1."""
    var model = call.text("variogram_model", String("spherical"))
    if model == "gaussian" or (model == "matern" and _smoothness(call) > 1.0):
        return String("gt(c,0)")
    return String("1-le(c,0)*gt(r,1)") if model == "power" else String("ge(c,c)")


def _semivariance(call: RuleCall, mut s: RuleStatement, h: Int, params: Int, exact: Bool) raises -> Int:
    """g at the distances h; `exact`: 0 at the distance 0. -1: a model without a formula here."""
    var model = call.text("variogram_model", String("spherical"))
    var text: String
    if model == "spherical":
        text = String("u=h/r; c+p*where(lt(u,1),1.5*u-0.5*u*u*u,1)")
    elif model == "exponential":
        text = String("c+p*(1-exp(-3*h/r))")
    elif model == "gaussian":
        text = String("u=h/r; c+p*(1-exp(-3.0625*u*u))")
    elif model == "hole-effect":
        text = String("u=3*h/r; c+p*(1-(1-u)*exp(-u))")
    elif model == "matern":
        var nu = _smoothness(call)
        if nu == 0.5:
            text = String("c+p*(1-exp(-h/r))")
        elif nu == 1.5:
            text = String("u=1.7320508075688772*h/r; c+p*(1-(1+u)*exp(-u))")
        elif nu == 2.5:
            text = String("u=2.23606797749979*h/r; c+p*(1-(1+u+u*u/3)*exp(-u))")
        else:
            return -1
    elif model == "power":
        text = String("z=le(h,0.0000000001); c+p*where(z,0,exp(r*log(where(z,1,h))))")
    elif model == "linear":
        text = String("c+p*h")
    elif model == "nugget":
        text = String("c+p*ge(h,0)")  # (of the extents of h, whatever it holds)
    else:
        return -1
    var names: List[String] = [String("h"), String("p"), String("r"), String("c")]
    var values: List[Int] = [h, s.p.narrow(params, 0, 0, 1), s.p.narrow(params, 0, 1, 1), s.p.narrow(params, 0, 2, 1)]
    var made = s.formula(text, names, values)
    if not exact:
        return made
    var apart = s.hold(s.formula(String("gt(h,0.0000000001)"), [String("h")], [h]))
    return s.p.mul(made, apart)


def kriged_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The estimate or its variance as the kriging system's (module note), -1 where these arguments have none."""
    var doc = JsonDoc()
    var raw = List[UInt8](capacity=call.arguments.byte_length())
    raw.extend(call.arguments.as_bytes())
    var root = json_parse(doc, raw)
    var style = json_member(doc, root, String("style"))
    var window = json_member(doc, root, String("n_closest_points"))
    if style < 0 or json_string_is(doc, style, String("masked")) or (window >= 0 and json_kind(doc, window) != JSON_NULL):
        return -1
    var grid = json_string_is(doc, style, String("grid"))
    var d = _axes_of(call)
    var params = s.hold(s.p.line(s.others[0]))
    var rows = s.arg(String(MEMBER_FIT_ROWS))
    var z = s.arg(String(MEMBER_FIT_TARGET))
    if rows < 0:
        var columns = List[Int]()
        for k in range(d):  # small-loop(the axes)
            columns.append(s.others[1 + k])
        rows = s.p.join(columns, 1)
        z = s.others[1 + d]
    var n = s.p.dim(rows, 0)
    if s.p.dim(rows, 1) != d or z < 0 or s.p.shapes[z].count() != n:
        return -1
    z = s.p.reshape(z, [n, 1])
    # the targets, a row each
    var named: List[String] = [String("xpoints"), String("ypoints"), String("zpoints")]
    var lines = List[Int]()
    var extents = List[Int]()  # (of the answer of a grid: the last axis first)
    for k in range(d):  # small-loop(the axes)
        var line = _points(call, s, doc, root, named[k])
        if line < 0:
            return -1
        lines.append(line)
        extents.insert(0, s.p.shapes[line].count())
    var t = call.out_shape.count()
    var at = List[Int]()
    for k in range(d):  # small-loop(the axes)
        if grid:
            var one = List[Int](length=d, fill=1)
            one[d - 1 - k] = s.p.shapes[lines[k]].count()
            at.append(s.p.reshape(_spread(s.p, s.p.reshape(lines[k], one), extents), [t, 1]))
        else:
            if s.p.shapes[lines[k]].count() != t:
                return -1
            at.append(s.p.reshape(lines[k], [t, 1]))
    var targets = s.p.join(at, 1)
    if (t + n) * n > _MOST_VALUES:
        return -1
    var gaps = apart_table(s, rows, rows, String("euclidean"), 2.0)
    var far = apart_table(s, targets, rows, String("euclidean"), 2.0)
    var between = _semivariance(call, s, gaps, params, True)
    var towards = _semivariance(call, s, far, params, call.truth("exact_values", True))
    if between < 0 or towards < 0:
        return -1
    if s.wants(String(MEMBER_FIT_ROWS)) or s.wants(named[0]) or s.wants(named[1]) or s.wants(named[2]):
        var corner = s.formula(_corner(call), [String("r"), String("c")], [s.p.narrow(params, 0, 1, 1), s.p.narrow(params, 0, 2, 1)])
        s.refuse(s.p.mul(s.formula(String("le(h,0.0000000001)"), [String("h")], [far]), corner),
                 String("a point asked for lies on a data point, where the estimate has a corner or a jump"))
        s.refuse(s.p.mul(s.formula(String("le(h,0.0000000001)"), [String("h")], [gaps]), s.p.pattern(n, RULE_NE)),
                 String("two data points stand on one place"))
    var made: Int
    if call.name.startswith("SimpleKriging."):
        var sill = s.p.add(s.p.narrow(params, 0, 0, 1), s.p.narrow(params, 0, 2, 1))
        var near = s.p.sub(sill, towards)  # (t, n)
        var weights = s.call(String("linalg.solve"), [String("a"), String("b")], [s.p.sub(sill, between), s.p.transpose(near)], [n, t])
        if call.output == 0:
            var mean = s.constant(call.real("mean", 0.0))
            made = s.p.add(s.p.matmul(s.p.transpose(weights), s.p.sub(z, mean)), mean)
        else:
            made = s.p.sub(sill, s.p.sum(s.p.mul(near, s.p.transpose(weights)), [1]))
    else:
        var drifts = s.p.full([n, 1], Float32(1))
        var asked = s.p.full([t, 1], Float32(1))
        var term = call.at("drift_terms")
        if term >= 0:
            var one = call.values[term].texts[0].copy() if len(call.values[term].texts) == 1 else call.text("drift_terms", String(""))
            if one != "regional_linear":
                return -1
            drifts = s.p.join([drifts, rows], 1)
            asked = s.p.join([asked, targets], 1)
        var q = s.p.dim(drifts, 1)
        var top = s.p.join([between, drifts], 1)
        var bottom = s.p.join([s.p.transpose(drifts), s.p.full([q, q], Float32(0))], 1)
        var right = s.p.join([towards, asked], 1)  # (t, n + q)
        var weights = s.call(String("linalg.solve"), [String("a"), String("b")], [s.p.join([top, bottom], 0), s.p.transpose(right)],
                             [n + q, t])
        if call.output == 0:
            made = s.p.matmul(s.p.transpose(s.p.narrow(weights, 0, 0, n)), z)
        else:
            made = s.p.sum(s.p.mul(right, s.p.transpose(weights)), [1])
    stated_checked(s, made, s.answer)
    return made
