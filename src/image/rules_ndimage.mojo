# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DERIVATIVE RULES OF ndimage's MAPS (lane w919, 2026-12-25; moved here unchanged from autograd/function_rules_maps.mojo by
lane w1110c), written with the rule kit and answered by image/rule_rows_image.mojo: the linear window filters, the gradient
magnitudes, the spline prefilters, the geometric maps, the Fourier filters and the measures by label. (The extremes and ranks
of windows: image/rules_windows.mojo.)

HOW A RULE USES THE LIBRARY. Most of these maps are linear in one argument, y = L v. The gradient of v is L^T G, and L is
never written here: it is asked of the function itself.
  A FILTER        L = C E, E the extension past the ends and C the filter over zeros. C^T is the same filter with every axis
                  read backwards, over G with zeros around it; E^T adds what lies outside back to the elements it was read
                  from (`_fold`; ndimage.map_coordinates of order 0 over 0, 1, 2, .. says which those are: `_read_from`).
  A GAUSSIAN'S WIDTH   d y / d sigma = sigma (the filter two orders up, less c times the filter): `_gaussian`, for a sigma that
                  is a tensor. How far such a filter reads is each call's own and no shape says it, so its adjoint is written
                  without it: the function itself over the line, continued as the boundary's own symmetry has it (`_line_back`).
  A SPLINE'S PREFILTER   its matrix is symmetric for the half-sample and periodic boundaries, and D A = A^T D with D =
                  diag(1/2, 1, .., 1, 1/2) for the whole-sample one, so the prefilter is its own adjoint between two scalings.
  A GEOMETRIC MAP the prefilter, then a local sum of (order + 1) taps an axis (`_taps`).

WHERE IT RUNS. Every number a rule computes is computed on the session's device. Places inside a line are whole numbers kept as
float values, exact up to 2^24 (`_MOST_PLACES`; a longer line has no rule).

WHERE NO DERIVATIVE EXISTS. The guard refuses in words, before a gradient is written: an answer that is not finite, a gradient
magnitude or a deviation of 0, a label without an element.

CARE: once per node, output and set of shapes; the loops are over axes, arguments, taps past the ends. Nothing runs per call or
per element. State: none. Unsafe memory operations: none."""
from autograd.function_rule_calls import (
    _settings, _wants_only, _count, _to_last, _eye, _axis_front, _axis_home, _broadcast_places, _product_back, rule_reads_all,
)
from autograd.function_rule_kit import RuleProgram, RuleCall, RuleBuild, RULE_EQ, RULE_GT, RULE_GE, RULE_LE
from autograd.function_rule_steps import _spread, _counting, _index, _add_at
from autograd.rankn import ShapeN, rn_broadcast
from core.native_json_value import json_float_text

#: the rules' numbers (the maps' range, 8970 .. 8988, is cut between the families the maps went to)
comptime FN_RULE_NDIMAGE_FIRST = 8975
comptime FN_RULE_NDIMAGE_LAST = 8980
comptime _FILTER = 8975     # linear window filters
comptime _MAGNITUDE = 8976  # gradient magnitudes
comptime _PREFILTER = 8977  # spline_filter, spline_filter1d
comptime _MOVE = 8978       # zoom, shift, rotate, affine_transform, map_coordinates
comptime _FOURIER = 8979    # fourier_uniform, fourier_ellipsoid, fourier_shift
comptime _MEASURE = 8980    # sum_labels, mean, variance, standard_deviation, center_of_mass
#: the Gaussian filters, the one rule here that reads a tensor given for a setting, sigma (image/rule_rows_image.mojo `traits`);
#: beside image/rules_fields.mojo's number, the maps' range being full
comptime FN_RULE_NDIMAGE_GAUSSIAN = 21781
#: the width up to which gaussian_filter leaves an axis as it is (image/ndi_entry.mojo _SIGMA_NONE)
comptime _NO_WIDTH = Float32(1e-15)

# session operation codes the kit has no method for (autograd/ops_api.mojo OPS_*, nn_scatter.mojo; not imported: the session's
# unit compiles no rule)
comptime _OP_FLOOR = 58
comptime _OP_MINIMUM = 66
comptime _OP_MAXIMUM = 67
comptime _OP_SCATTER_ND = 117

#: float32 holds every whole number up to here: the longest line whose places a rule counts
comptime _MOST_PLACES = 16777216
#: how far ndimage extends a line before the prefilter of 'nearest' and 'grid-constant' (scipy's number, and this library's:
#: image/resample_body.mojo IMG_NPAD). A compile-time number, no state
comptime _SPLINE_PAD = 12


# ================================================================================================ the table
def fn_ndimage_find(name: String) raises -> Int:
    """The rule of the map `name`, -1 for none here. Once per function node per session."""
    if not name.startswith("ndimage."):
        return -1
    if (name == "ndimage.correlate1d" or name == "ndimage.convolve1d" or name == "ndimage.correlate"
            or name == "ndimage.convolve" or name == "ndimage.uniform_filter1d" or name == "ndimage.uniform_filter"
            or name == "ndimage.prewitt" or name == "ndimage.sobel" or name == "ndimage.laplace"):
        return _FILTER
    # gaussian_filter, gaussian_filter1d, gaussian_laplace, gaussian_gradient_magnitude; fourier_gaussian
    if name.startswith("ndimage.gaussian_") or name == "ndimage.fourier_gaussian":
        return FN_RULE_NDIMAGE_GAUSSIAN
    if name == "ndimage.generic_gradient_magnitude":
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


def fn_ndimage_words(name: String) raises -> String:
    """What the rule of the map `name` serves, or why it has none, for a refusal; empty: nothing to add. Error path only."""
    if not name.startswith("ndimage."):
        return String("")
    if (name.find("minimum") >= 0 or name.find("maximum") >= 0 or name.find("extrema") >= 0 or name.find("grey") >= 0
            or name.find("morphological") >= 0 or name.find("tophat") >= 0 or name.find("rank") >= 0
            or name.find("median") >= 0 or name.find("percentile") >= 0):
        if name.endswith("_position"):
            return String(". Its answer is where an element stands: a whole number, which has no derivative")
        return String("")  # (lane w1106: these have a rule, and its words, in image/rules_windows.mojo)
    if name == "ndimage.map_coordinates":
        return String(". Its rule serves a real input and its coordinates, with respect to input and coordinates")
    if name == "ndimage.affine_transform":
        return String(". Its rule serves a real input and a matrix, with respect to input and matrix; the offset and the output's "
                      "shape are numbers")
    if fn_ndimage_find(name) == _MEASURE:
        return String(". Its rule serves input, not the labels")
    if name.startswith("ndimage.corr") or name.startswith("ndimage.conv"):
        return String(". Its rule serves real numbers, with respect to input and weights (weights without axes)")
    if name == "ndimage.fourier_gaussian":
        return String(". Its rule serves input and sigma")
    if name.startswith("ndimage.fourier_"):
        return String(". Its rule serves input; the size or the shift is a number")
    if fn_ndimage_find(name) == FN_RULE_NDIMAGE_GAUSSIAN:
        return String(". Its rule serves a real input and sigma, for the radius the call has, with one boundary mode "
                      "(gaussian_filter: one an axis), with respect to input and sigma")
    if fn_ndimage_find(name) >= 0:
        return String(". Its rule serves a real input, with one boundary mode (uniform_filter: one an axis), with respect to input")
    return String("")


def fn_ndimage_rule(rule: Int, call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """The programs of `rule` for this node into `r`; False: no rule for these arguments (module note)."""
    if not rule_reads_all(call):
        return False
    if rule == _FOURIER or call.name == "ndimage.fourier_gaussian":
        return _fourier(call, r) if len(call.array_keys) == 1 else _fourier_width(call, r)
    if call.complex:
        return False
    if rule == FN_RULE_NDIMAGE_GAUSSIAN:
        # (a width that is a number of the call: how far the filter reads is known here, and the filters' own rules serve it)
        if len(call.array_keys) > 1:
            return _gaussian(call, r)
        return _magnitude(call, r) if call.name == "ndimage.gaussian_gradient_magnitude" else _filter(call, r)
    if rule == _FILTER:
        return _filter(call, r)
    if rule == _MAGNITUDE:
        return _magnitude(call, r)
    if rule == _PREFILTER:
        return _prefilter(call, r)
    if rule == _MOVE:
        return _move(call, r)
    return _measure(call, r)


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
    var edge = String(", \"mode\": \"") + call.text("mode", String("reflect")) + "\", \"cval\": " + json_float_text(call.real("cval", 0.0))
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


# ------------------------------------------------------------------------------------------------ a Gaussian's width
struct _GaussLines(Movable):
    """The line filters of one Gaussian call whose sigma is a tensor: by filtered axis (the k-th of `axes`), its width, a value
    of one element, and its radius, -1 where truncate times the width gives it."""
    var axes: List[Int]
    var widths: List[Int]
    var radii: List[Int]
    #: by axis of the array, the boundary
    var modes: List[String]
    var truncate: String
    var cval: String

    def __init__(out self, axes: List[Int], radii: List[Int], modes: List[String], truncate: Float64, cval: Float64):
        self.axes = axes.copy()
        self.widths = List[Int]()
        self.radii = radii.copy()
        self.modes = List[String]()
        for d in range(len(modes)):  # small-loop(the axes)
            # (where a filter reads, not a place: its 'wrap' has the period n)
            self.modes.append(String("wrap") if modes[d] == "grid-wrap" else modes[d].copy())
        self.truncate = json_float_text(truncate)
        self.cval = json_float_text(cval)

    def line(self, mut p: RuleProgram, v: Int, axis: Int, k: Int, order: Int, mode: String, cval: String) raises -> Int:
        """v filtered along `axis` by the k-th line's Gaussian of `order`: the function's own pass (an axis of width 0 is left
        as it is, as there)."""
        var members = String("\"input\": {\"@input\": 0}, \"sigma\": {\"@value\": 1}, \"order\": ") + String(order)
        members += String(", \"axes\": [") + String(axis) + "], \"mode\": \"" + mode + "\", \"cval\": " + cval
        if self.radii[k] >= 0:
            members += String(", \"radius\": ") + String(self.radii[k])
        else:
            members += String(", \"truncate\": ") + self.truncate
        var dims = p.dims(v)
        return p.call(String("ndimage.gaussian_filter"), [v, self.widths[k]], members, dims)


def _line_back(mut p: RuleProgram, lines: _GaussLines, v: Int, k: Int, order: Int) raises -> Int:
    """The adjoint of the k-th line filter of `order` over v, without the filter's radius. Its weights are even about their
    middle for an even order and odd for an odd one, so the filter C of an endless line has C' = C or -C, and a boundary is a
    line continued with a symmetry C keeps:
      constant            C' over zeros
      wrap                C' over the period
      reflect             even: the filter is its own adjoint. Odd: C over the period 2 n of (-g, g read backwards), its first n
      mirror              even: D^-1 F D with D = diag(1/2, 1, .., 1, 1/2), as a prefilter's. Odd: D C over the period 2 n - 2 of
                          (0, -g inside, 0, g inside read backwards), its first n
      nearest             C' over zeros, and at each end element the sum of g times what the filter read of it past the end:
                          the filter of a 1 there with this boundary, less that with zeros"""
    var axis = lines.axes[k]
    var mode = lines.modes[axis].copy()
    var n = p.dim(v, axis)
    var odd = order % 2 == 1
    var none = String("0.0")
    if mode == "constant" or mode == "wrap" or (mode == "reflect" and not odd):
        return p.scale(lines.line(p, v, axis, k, order, mode, none), Float32(-1) if odd else Float32(1))
    if mode == "reflect":
        var turned = p.flip(v, [axis])
        var both = p.join([p.scale(v, Float32(-1)), turned], axis)
        return p.narrow(lines.line(p, both, axis, k, order, String("wrap"), none), axis, 0, n)
    if mode == "mirror":
        if not odd:
            var held = p.ends(v, axis, Float32(2), Float32(1), Float32(2))
            return p.ends(lines.line(p, held, axis, k, order, mode, none), axis, Float32(0.5), Float32(1), Float32(0.5))
        if n < 3:
            return p.scale(v, Float32(0))  # (an odd filter of a line even about both of its places)
        var inside = p.narrow(v, axis, 1, n - 2)
        var turned = p.flip(inside, [axis])
        var gap = p.scale(p.narrow(v, axis, 0, 1), Float32(0))
        var both = p.join([gap, p.scale(inside, Float32(-1)), gap, turned], axis)
        var found = p.narrow(lines.line(p, both, axis, k, order, String("wrap"), none), axis, 0, n)
        return p.ends(found, axis, Float32(0.5), Float32(1), Float32(0.5))
    var made = p.scale(lines.line(p, v, axis, k, order, String("constant"), none), Float32(-1) if odd else Float32(1))
    # (one row an end element: the first and the last, which is one for a line of one)
    var one = p.full([1, 1], Float32(1))
    var ends = p.pad(one, 1, 0, n - 1)
    if n > 1:
        ends = p.join([ends, p.pad(one, 1, n - 1, 0)], 0)
    var outside = p.sub(lines.line(p, ends, 1, k, order, mode, none), lines.line(p, ends, 1, k, order, String("constant"), none))
    var added = p.matmul(outside, _axis_front(p, v, axis))
    if n > 2:
        var rest = p.dim(added, 1)
        added = p.join([p.narrow(added, 0, 0, 1), p.full([n - 2, rest], Float32(0)), p.narrow(added, 0, 1, 1)], 0)
    return p.add(made, _axis_home(p, added, p.dims(made), axis))


def _gaussian(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """gaussian_filter, gaussian_filter1d, gaussian_laplace and gaussian_gradient_magnitude with sigma a tensor: one number, or
    one for each filtered axis.

    THE WIDTH. The weights of a line are w = q_p(j) e(j) / sum e with e = exp(-j^2 / (2 sigma^2)) and q_p e the p-th derivative of e.
    With e' and e'' the derivatives in the place, d e / d sigma = sigma e'' + e / sigma, so for the taps the call has (its radius
    is held: a whole number, which moves with sigma in steps)
        d w_p / d sigma = sigma (w_(p + 2) - c w_p),   c = the sum of the weights w_2
    and the derivative of the pass is sigma (the pass two orders up, less c times the pass): two passes of the library's own filter
    over what the pass read, c one of them over a single 1 continued without an end. The passes of a call are one after another,
    each with its own boundary, so the gradient is carried back through them from the last to the first, once for sigma and the
    input together. gaussian_laplace is a sum of such chains, one an axis, and the magnitude the root of the sum of their squares.

    WAITS. Every pass of the library's filter ends with a wait for the device, whatever its sigma (image/ndi_device.mojo
    `ndi_run_device`). A pass whose sigma is a tensor also reads that one number first, as the call itself does: the filter's
    length and weights are made from it on the host. A call whose sigma is a number never comes here, and its backward reads
    nothing."""
    var ii = call.array("input")
    var iw = call.array("sigma")
    if ii < 0 or iw < 0 or len(call.array_keys) != 2:  # (another setting given as a tensor)
        return False
    var rank = call.in_shapes[ii].ndim
    var pads = List[Int]()
    var modes = List[String]()
    if rank < 1 or not _reach(call, rank, pads, modes):
        return False
    var axes = List[Int]()
    if call.name.endswith("1d"):
        var axis = call.whole("axis", -1)
        axes.append(axis + rank if axis < 0 else axis)
    else:
        axes = _axes_given(call, rank)
    var count = len(axes)
    var given = call.in_shapes[iw].count()
    if given != 1 and given != count:
        return False
    var root = call.name == "ndimage.gaussian_gradient_magnitude"
    var several = root or call.name == "ndimage.gaussian_laplace"
    var asked = _reals(call, String("order"), count, 0.0)
    var reals = _reals(call, String("radius"), count, -1.0)
    var radii = List[Int]()
    for k in range(count):  # small-loop(the filtered axes)
        radii.append(Int(reals[k]))
    var lines = _GaussLines(axes, radii, modes, call.real("truncate", 4.0), call.real("cval", 0.0))
    var moves = r.wants(iw)
    if root:
        r.refuse_answer(True, String("the gradient magnitude is 0 somewhere, where it has no derivative"))
    else:
        var flag = r.bad_answer(False)
        if moves:
            # (an axis of width 0 is left as it is: at order 0 what every small width does too, at a higher order a jump.
            # gaussian_filter alone takes one)
            var each = r.guard.line(r.guard.values(iw, call.in_ids[iw]))
            for k in range(count):  # small-loop(the filtered axes)
                if Int(asked[k]) > 0:
                    var own = each if given == 1 else r.guard.narrow(each, 0, k, 1)
                    flag = r.guard.join([flag, r.guard.compare(RULE_LE, own, r.guard.number(own, _NO_WIDTH))], 0)
        r.refuse_if(flag, String("the answer is not finite, or sigma is 0 on an axis filtered with an order above 0, which "
                                 "scipy.ndimage.gaussian_filter leaves as it is: the answer jumps there and has no slope in sigma"))
    var x = r.keep_input(ii) if moves or root else -1
    var y = r.keep_answer() if root or (moves and not several) else -1
    var width = r.keep_input(iw)
    var g = r.gradient()
    ref p = r.backward
    if x >= 0:
        x = p.values(x, call.in_ids[ii])
    width = p.line(p.values(width, call.in_ids[iw]))
    for k in range(count):  # small-loop(the filtered axes)
        lines.widths.append(width if given == 1 else p.narrow(width, 0, k, 1))
    var levels = List[Int]()  # by filtered axis, c
    if moves:
        var one = p.full([1], Float32(1))
        for k in range(count):  # small-loop(the filtered axes)
            if k > 0 and given == 1 and radii[k] == radii[0]:
                levels.append(levels[0])
                continue
            var level = lines.line(p, one, 0, k, 2, String("nearest"), String("0.0"))
            levels.append(p.reshape(level, List[Int](length=rank, fill=1)))
    var slopes = List[Int](length=count, fill=-1)
    if root:
        g = p.div(g, y)
    for term in range(count if several else 1):  # small-loop(the filtered axes)
        var orders = List[Int]()
        for k in range(count):  # small-loop(as above)
            if several:
                orders.append((1 if root else 2) if k == term else 0)
            else:
                orders.append(Int(asked[k]))
        # what each pass reads, and the last one's answer
        var seen = List[Int]()
        if x >= 0:
            seen.append(x)
            for k in range(count):  # small-loop(the passes)
                if k == count - 1 and not several:
                    seen.append(y)
                else:
                    seen.append(lines.line(p, seen[k], axes[k], k, orders[k], lines.modes[axes[k]], lines.cval))
        var pulled = p.mul(g, seen[count]) if root else g
        for back in range(count):  # small-loop(the passes, the last first)
            var k = count - 1 - back
            if moves:
                var up = lines.line(p, seen[k], axes[k], k, orders[k] + 2, lines.modes[axes[k]], lines.cval)
                var moved = p.sub(up, p.mul(seen[k + 1], levels[k]))
                var slope = p.sum(p.line(p.mul(pulled, moved)), [0])
                slopes[k] = slope if slopes[k] < 0 else p.add(slopes[k], slope)
            if k > 0 or r.wants(ii):
                var turned = _line_back(p, lines, pulled, k, orders[k])
                if not moves and not several and orders[k] % 2 == 1:
                    # (an axis left as it is passes the gradient on as it is, where an odd filter's adjoint has the other sign)
                    var flat = p.compare(RULE_LE, lines.widths[k], p.number(lines.widths[k], _NO_WIDTH))
                    turned = p.pick(p.reshape(flat, List[Int](length=rank, fill=1)), pulled, turned)
                pulled = turned
        if r.wants(ii):
            r.give(ii, pulled)
    if not moves:
        return True
    var total = slopes[0]
    if given == 1:
        for k in range(1, count):  # small-loop(the filtered axes)
            total = p.add(total, slopes[k])
    else:
        total = p.join(slopes, 0)
    r.give(iw, p.reshape(p.mul(total, width), call.in_shapes[iw].dims()))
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
    var angle = String("\"x\": {\"@array\": [") + json_float_text(call.real("angle", 0.0)) + "]}"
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


def _fourier_width(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """fourier_gaussian with sigma a tensor, one number or one an axis: y = x h, h = exp(-2 pi^2 sum_a (f_a sigma_a)^2), f_a the
    frequency of an element along axis a over the axis' length (image/ndi_fourier.mojo). In sigma_a the slope of y is
    -4 pi^2 sigma_a f_a^2 y, so its gradient is -4 pi^2 sigma_a times the sum over the axis of f_a^2 times the sums of g y (both
    parts of a complex answer) at each place of it. In the input: g times h, the function's answer for ones. (The box and the
    ellipsoid have a sine's and a Bessel function's slope in their size and the shift a phase's: other formulas, not here.)"""
    var ii = call.array("input")
    var iw = call.array("sigma")
    if ii < 0 or iw < 0 or len(call.array_keys) != 2 or call.in_ids[ii]:
        return False
    var whole = call.out_shape.dims()
    if call.complex:
        _ = whole.pop()
    var rank = len(whole)
    var given = call.in_shapes[iw].count()
    if rank < 1 or call.in_shapes[ii].ndim != call.out_shape.ndim or (given != 1 and given != rank):
        return False
    var moves = r.wants(iw)
    if moves:
        r.refuse_answer(False, String("the answer is not finite"))
    var y = r.keep_answer() if moves else -1
    var width = r.keep_input(iw)
    var g = r.gradient()
    ref p = r.backward
    width = p.line(p.values(width, call.in_ids[iw]))
    if r.wants(ii):
        # (one number for every axis reaches a call inside a rule as a tensor of no axis)
        var sigma = p.reshape(width, List[Int]()) if given == 1 else width
        var ones = p.full(whole, Float32(1))
        var factor = p.call(call.name, [ones, sigma], String("\"input\": {\"@input\": 0}, \"sigma\": {\"@value\": 1}")
                            + _settings(call, [String("sigma")]), whole)
        if call.complex:
            var wide = whole.copy()
            wide.append(1)
            factor = p.reshape(factor, wide)
        r.give(ii, p.mul(g, factor))
    if not moves:
        return True
    var shared = p.mul(g, y)
    var length = call.whole("n", -1)
    var real_axis = call.whole("axis", -1)
    if real_axis < 0:
        real_axis += rank
    var slopes = List[Int]()
    for a in range(rank):  # small-loop(the axes)
        var d = whole[a]
        var others = List[Int]()
        for b in range(p.rank(shared)):  # small-loop(the axes, and a complex answer's parts)
            if b != a:
                others.append(b)
        var line = p.line(p.sum(shared, others))
        var places = _counting(p, d)
        var over = d
        if a == real_axis and length >= 0:
            over = length
        elif d > 1:  # (from the middle on the frequencies are below 0)
            var late = p.compare(RULE_GE, places, p.number(places, Float32((d + 1) // 2)))
            places = p.sub(places, p.scale(late, Float32(d)))
        var f = p.scale(places, Float32(1.0 / Float64(max(over, 1))))
        slopes.append(p.sum(p.mul(line, p.mul(f, f)), [0]))
    var total = slopes[0]
    if given == 1:
        for a in range(1, rank):  # small-loop(the axes)
            total = p.add(total, slopes[a])
    else:
        total = p.join(slopes, 0)
    r.give(iw, p.reshape(p.scale(p.mul(total, width), Float32(-39.47841760435743)), call.in_shapes[iw].dims()))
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
