# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""STEPS OF A FIELD, AND IMAGES RESIZED AND WARPED, AS THEIR OWN FORMULAS (lane w1106g, 2026-12-30; docs/plans/SCIENTIFIC_COMPOSITION.md
part (d), T4), over autograd/function_rule_state.mojo.

  image.resize, rescale              a linear map an axis (the smoothing before a reduction, the spline or the filter), one after another;
                                     where the answer was clipped it is the image's least or greatest value
  image.resample_to_spacing          the same with its clip of each slice between the two stages (labels: no rule)
  medimg.warp                        ndimage.map_coordinates at the grid plus the field, whose own rule serves the image and the field
  medimg.compose_displacement_fields second + first read at the grid plus second: map_coordinates again, a component at a time
  pde.shallow_water                  the steps written again: Rusanov's flux through each face, the step the greatest speed allows
  pde.spectral_burgers               the steps on the coefficients of the modes kept (|m| <= n / 3), their cosines and sines written out
  (the linear steppers of pde: autograd/rules_linear_steps.mojo)

AN AXIS' MAP IS ASKED OF THE FUNCTION ITSELF: the resize of the identity along its rows, the columns kept, is the matrix of the axis by
the call's own convention, order, boundary and smoothing. Nothing here knows a filter's taps.

THE CHECK: where a formula does not give the function's own answer to 0.002 of the field's size, the backward is refused in words.
REFUSED in words: a box or a reducing_gap, an axis above 4,096, more than 256 steps of the shallow water and 1,024 of Burgers' equation,
labels. The registrations (register_rigid, register_affine, demons_registration) answer what their last iteration left: they have no
equation the answer solves.

CARE: once per node, output and set of shapes; the loops are over a call's axes and a solver's steps. State: none. Unsafe memory
operations: none."""
from autograd.function_rule_kit import RuleCall, rule_axes_text, RULE_EQ, RULE_GT, RULE_LT
from autograd.function_rule_parts import FIELDS_FIRST
from autograd.function_rule_state import RuleStatement
from autograd.function_rules_expr import rule_row
from autograd.function_rules_maps import _counting, _spread, _value_text
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_INT, SCHEMA_VALUE_TEXT

comptime FIELD_NAMES: StaticString = """
image.resize,image.rescale,image.resample_to_spacing,medimg.warp,medimg.compose_displacement_fields
pde.shallow_water,pde.spectral_burgers
"""

comptime _MOST_AXIS = 4096
comptime _MOST_WATER = 256
comptime _MOST_BURGERS = 1024


def fields_find(name: String) raises -> Int:
    var row = String("")
    return FIELDS_FIRST if rule_row(FIELD_NAMES, name, row) >= 0 else -1


def fields_words(name: String) raises -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if name.startswith("medimg.register_") or name == "medimg.demons_registration":
        return String(". It answers what its last iteration left, which solves no equation: differentiate the loss through warp at the "
                      + "transform it found")
    if fields_find(name) < 0:
        return String("")
    if name.startswith("image."):
        return String(". Its rule serves the image, by any convention and order, without box or reducing_gap; a label image is a choice "
                      + "at each voxel")
    if name.startswith("medimg."):
        return String(". Its rule serves the image and the fields")
    return String(". Its rule serves the fields at the start, for at most 256 steps of the shallow water and 1,024 of Burgers' equation")


def fields_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The function's formula for the output asked for, -1 where these arguments have none here."""
    if call.complex:
        return -1
    ref name = call.name
    if name == "pde.shallow_water":
        return _water(call, s)
    if call.output != 0:
        return -1
    if name == "pde.spectral_burgers":
        return _burgers(call, s)
    if name == "medimg.warp":
        return _warped(call, s)
    if name == "medimg.compose_displacement_fields":
        return _composed(call, s)
    if name == "image.resample_to_spacing":
        return _respaced(call, s)
    return _resized(call, s)


def _checked(mut s: RuleStatement, made: Int, known: Int) raises:
    """Refuses where `made` is not the function's own answer `known`, by the size of the greatest value."""
    var a = s.hold(s.p.line(made))
    var b = s.p.line(known)
    var most = s.p.worst(s.p.abs(b))
    var off = s.formula(String("gt(abs(a-b),0.002*m+0.00001)"), [String("a"), String("b"), String("m")], [a, b, most])
    s.refuse(off, String("the steps written again do not give the function's answer in float32"))


# ================================================================================================ images
def _along(mut s: RuleStatement, x: Int, table: Int, axis: Int) raises -> Int:
    """x with its `axis` of length n mapped by `table` (m, n)."""
    var r = s.p.rank(x)
    var order = List[Int]()
    var home = List[Int]()
    var lines = 1
    for k in range(r):  # small-loop(the image's axes: at most 5)
        if k != axis:
            order.append(k)
            lines *= s.p.dim(x, k)
        home.append(k if k < axis else k - 1)
    order.append(axis)
    home[axis] = r - 1
    var moved = s.p.permute(x, order)
    var dims = s.p.dims(moved)
    var flat = s.p.reshape(moved, [lines, s.p.dim(x, axis)])
    var made = s.p.matmul(flat, s.p.transpose(table))
    dims[r - 1] = s.p.dim(table, 0)
    return s.p.permute(s.p.reshape(made, dims), home)


def _axis_map(mut s: RuleStatement, n: Int, m: Int, words: String) raises -> Int:
    """(m, n): the matrix of one axis of a resize by the settings `words`, held."""
    var unit = s.p.pattern(n, RULE_EQ)
    var members = String("\"image\": {\"@input\": 0}, \"output_shape\": [") + String(m) + ", " + String(n) + "]" + words
    return s.p.call(String("image.resize"), [unit], members, [m, n])


def _numbers(call: RuleCall, name: String, count: Int) -> List[Float64]:
    """Setting `name` as `count` numbers: a list as it is, one number for all; empty where it was not given."""
    var at = call.at(name)
    if at < 0:
        return List[Float64]()
    if len(call.values[at].numbers) > 1 or (len(call.values[at].numbers) == 1 and count == 1):
        return call.values[at].numbers.copy()
    var one = call.values[at].numbers[0] if len(call.values[at].numbers) == 1 else call.values[at].number
    return List[Float64](length=count, fill=one)


def _resized(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var x = s.arg(String("image"))
    if x < 0 or call.at("box") >= 0 or call.at("reducing_gap") >= 0:
        return -1
    var r = s.p.rank(x)
    if r < 1 or call.out_shape.ndim != r:
        return -1
    var skimage = call.text("convention", String("skimage")) == "skimage"
    var words = String("")
    for k in range(len(call.keys)):  # small-loop(the call's named values)
        ref key = call.keys[k]
        if key == "convention" or key == "resample" or key == "order" or key == "mode" or key == "numeric_mode":
            var fine = True
            words += String(", \"") + key + "\": " + _value_text(call.values[k], fine)
    var smooths = False
    var sigmas = List[Float64](length=r, fill=0.0)
    if skimage:
        words += ", \"clip\": false, \"preserve_range\": true"
        for k in range(r):  # small-loop(the image's axes: at most 5)
            smooths = smooths or call.out_shape.d[k] < s.p.dim(x, k)
        if call.at("anti_aliasing") >= 0:
            smooths = call.truth("anti_aliasing", False)
        if smooths:
            sigmas = _numbers(call, String("anti_aliasing_sigma"), r)
            if len(sigmas) == 0:
                for k in range(r):  # small-loop(as above)
                    var factor = Float64(s.p.dim(x, k)) / Float64(call.out_shape.d[k])
                    sigmas.append(max((factor - 1.0) / 2.0, 0.0))
            if len(sigmas) != r:
                return -1
    var still = s.hold(x)
    var made = s.p.sub(x, still)  # (what the image moves by: a constant beside it, cval's share, is in the answer)
    for k in range(r):  # small-loop(the image's axes: at most 5)
        var n = s.p.dim(x, k)
        var m = call.out_shape.d[k]
        if n > _MOST_AXIS or m > _MOST_AXIS:
            return -1
        if n == m and sigmas[k] <= 1e-15:
            continue
        var own = words.copy()
        if skimage:
            own += String(", \"anti_aliasing\": ") + (String("true") if smooths else String("false"))
            if smooths:
                own += String(", \"anti_aliasing_sigma\": [") + String(sigmas[k]) + ", 0.0]"
        made = _along(s, made, _axis_map(s, n, m, own), k)
    var known = s.p.add(s.answer, made)
    if not skimage or not call.truth("clip", True) or call.whole("order", 1) < 2:
        return known  # (a mean of neighbours never leaves the image's range)
    # the answer before the clip, asked of the function again: where it differs the answer is an end of the image's range
    var again = String("\"image\": {\"@input\": 0}, \"clip\": false")
    for k in range(len(call.keys)):  # small-loop(the call's named values)
        if call.keys[k] == "output_shape":
            again += String(", \"output_shape\": ") + rule_axes_text(call.whole_list("output_shape"))  # (whole numbers, as given)
        elif call.keys[k] != "clip" and call.keys[k] != "device":
            var fine = True
            again += String(", \"") + call.keys[k] + "\": " + _value_text(call.values[k], fine)
            if not fine:
                return -1
    var free = s.p.call(call.name, [still], again, call.out_shape.dims())
    var ones = List[Int](length=r, fill=1)
    var top = s.p.reshape(s.p.worst(x), ones)
    var bottom = s.p.reshape(s.p.scale(s.p.worst(s.p.scale(x, Float32(-1))), Float32(-1)), ones)
    var over = s.p.compare(RULE_GT, free, s.answer)
    var under = s.p.compare(RULE_LT, free, s.answer)
    return s.p.pick(over, top, s.p.pick(under, bottom, known))


def _separate(call: RuleCall, current: List[Float64], target: List[Float64], spatial: Int) -> Int:
    """The spatial axis nnU-Net resamples on its own, -1 for none (image/image_plan.mojo `img_separate_z`, the same float64 statements)."""
    var most = call.real("separate_z_anisotropy_threshold", 3.0)
    var forced = call.at("force_separate_z") >= 0
    if forced and not call.truth("force_separate_z", False):
        return -1
    for turn in range(2):  # small-loop(the current spacing, then the new one)
        var of = current.copy() if turn == 0 else target.copy()
        var low = of[0]
        var high = of[0]
        for k in range(len(of)):  # small-loop(two or three axes)
            low = min(low, of[k])
            high = max(high, of[k])
        if not forced and not (high / low > most):
            continue
        var found = -1
        var count = 0
        for k in range(len(of)):  # small-loop(as above)
            if high / of[k] == 1.0:
                found = k
                count += 1
        return found if count == 1 and spatial == 3 else -1
    return -1


def _respaced(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var x = s.arg(String("data"))
    if x < 0 or call.truth("is_seg", False):
        return -1
    var r = s.p.rank(x)
    if call.out_shape.ndim != r:
        return -1
    var channel = -1
    if call.at("channel_axis") >= 0:
        channel = call.whole("channel_axis", 0)
        channel = channel if channel >= 0 else channel + r
    var axes = List[Int]()
    for k in range(r):  # small-loop(the volume's axes: at most 4)
        if k != channel:
            axes.append(k)
    var current = _numbers(call, String("current_spacing"), len(axes))
    var target = _numbers(call, String("new_spacing"), len(axes))
    if len(current) != len(axes) or len(target) != len(axes):
        return -1
    var alone = _separate(call, current, target, len(axes))
    var slices = axes[alone] if alone >= 0 else -1
    var made = x
    var moved = False
    var last = -1
    for k in range(r):  # small-loop(as above)
        var n = s.p.dim(x, k)
        var m = call.out_shape.d[k]
        if n == m:
            continue
        if n > _MOST_AXIS or m > _MOST_AXIS:
            return -1
        var order = call.whole("order_z", 0) if k == slices else call.whole("order", 3)
        var words = String(", \"order\": ") + String(order)
        words += ", \"mode\": \"edge\", \"clip\": false, \"preserve_range\": true, \"anti_aliasing\": false"
        var table = _axis_map(s, n, m, words)
        if k == slices:
            last = table
        else:
            made = _along(s, made, table, k)
            moved = True
    if moved or last < 0:
        # each channel and slice is clipped to its own range before the slices are read between
        var over = List[Int]()
        for k in range(r):  # small-loop(as above)
            if k != channel and k != slices:
                over.append(k)
        var top = s.p.largest(x, over)
        var bottom = s.p.scale(s.p.largest(s.p.scale(x, Float32(-1)), over), Float32(-1))
        var held = s.hold(made)
        made = s.p.pick(s.p.compare(RULE_GT, held, s.hold(top)), top, made)
        made = s.p.pick(s.p.compare(RULE_LT, held, s.hold(bottom)), bottom, made)
    if last >= 0:
        made = _along(s, made, last, slices)
    _checked(s, made, s.answer)
    return made


def _places_of(mut s: RuleStatement, field: Int) raises -> Int:
    """The grid of a displacement field (d, ..) plus the field: where each point reads."""
    var d = s.p.dim(field, 0)
    var dims = s.p.dims(field)
    var lines = List[Int]()
    for k in range(d):  # small-loop(the field's axes: at most 3)
        var shape = dims.copy()
        shape[0] = 1
        var along = List[Int](length=len(dims), fill=1)
        along[k + 1] = dims[k + 1]
        lines.append(_spread(s.p, s.p.reshape(_counting(s.p, dims[k + 1]), along), shape))
    return s.p.add(s.p.join(lines, 0), field)


def _warped(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var x = s.arg(String("image"))
    var field = s.arg(String("displacement_field"))
    if x < 0 or field < 0 or s.p.rank(field) != s.p.rank(x) + 1 or s.p.dim(field, 0) != s.p.rank(x):
        return -1
    var named: List[String] = [String("order")]
    var order = call.whole("order", 1)
    var values: List[SchemaValue] = [SchemaValue(SCHEMA_VALUE_INT, Float64(order), Int64(order), String(""))]
    for k in range(len(call.keys)):  # small-loop(the call's named values)
        if call.keys[k] == "mode" or call.keys[k] == "cval" or call.keys[k] == "prefilter":
            named.append(call.keys[k].copy())
            values.append(call.values[k].copy())
    return s.call_with(String("ndimage.map_coordinates"), [String("input"), String("coordinates")], [x, _places_of(s, field)], named,
                       values, call.out_shape.dims())


def _composed(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var first = s.arg(String("first"))
    var second = s.arg(String("second"))
    if first < 0 or second < 0 or s.p.rank(first) != s.p.rank(second) or s.p.rank(first) < 2:
        return -1
    var d = s.p.dim(first, 0)
    var dims = s.p.dims(first)
    var grid = s.p.dims(first)
    _ = grid.pop(0)
    if len(grid) != d:
        return -1
    var places = _places_of(s, second)
    var named: List[String] = [String("order"), String("mode")]
    var values: List[SchemaValue] = [SchemaValue(SCHEMA_VALUE_INT, 1.0, Int64(1), String("")),
                                     SchemaValue(SCHEMA_VALUE_TEXT, 0.0, String("nearest"))]
    var parts = List[Int]()
    dims[0] = 1
    for k in range(d):  # small-loop(the field's axes: at most 3)
        var one = s.p.reshape(s.p.narrow(first, 0, k, 1), grid)
        var read_there = s.call_with(String("ndimage.map_coordinates"), [String("input"), String("coordinates")], [one, places], named,
                                     values, grid)
        parts.append(s.p.reshape(read_there, dims))
    var made = s.p.add(second, s.p.join(parts, 0))
    _checked(s, made, s.answer)
    return made


# ================================================================================================ the shallow water
def _faces(mut s: RuleStatement, state: List[Int], axis: Int, bc: String, gravity: Int) raises -> List[Int]:
    """What each cell loses along `axis` (the flux through its later face less the one through its earlier), of its depth, of the
    momentum along the axis and of the other: `state` holds the three in that order (pde/pde_body.mojo `pde_sw_face`)."""
    var n = s.p.dim(state[0], axis)
    var sides = List[Int]()  # the three of the cell before each of the n + 1 faces, then of the one after
    for later in range(2):  # small-loop(the earlier cells, then the later)
        for k in range(3):  # small-loop(the depth and the two momenta)
            var at = 0 if later == 0 else n - 1
            var beyond: Int
            if bc == "periodic":
                beyond = s.p.narrow(state[k], axis, n - 1 - at, 1)
            else:
                beyond = s.p.narrow(state[k], axis, at, 1)
                if bc == "wall" and k == 1:
                    beyond = s.p.scale(beyond, Float32(-1))
            if later == 0:
                sides.append(s.p.join([beyond, state[k]], axis))
            else:
                sides.append(s.p.join([state[k], beyond], axis))
    sides.append(gravity)
    var names: List[String] = [String("h"), String("m"), String("t"), String("k"), String("p"), String("r"), String("g")]
    var head = String("U=where(gt(h,0),m/where(gt(h,0),h,1),0); V=where(gt(k,0),p/where(gt(k,0),k,1),0); ")
    head += "L=abs(U)+where(gt(h,0),sqrt(g*where(gt(h,0),h,1)),0); R=abs(V)+where(gt(k,0),sqrt(g*where(gt(k,0),k,1)),0); "
    head += "A=where(ge(L,R),L,R); "
    var through: List[String] = [
        String("0.5*(m+p-A*(k-h))"),
        String("0.5*(m*U+0.5*g*h*h+p*V+0.5*g*k*k-A*(p-m))"),
        String("0.5*(U*t+V*r-A*(r-t))"),
    ]
    var lost = List[Int]()
    for k in range(3):  # small-loop(as above)
        var flux = s.formula(head + through[k], names, sides)
        lost.append(s.p.sub(s.p.narrow(flux, axis, 1, n), s.p.narrow(flux, axis, 0, n)))
    return lost^


def _water(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var state: List[Int] = [s.arg(String("h")), s.arg(String("hu")), s.arg(String("hv"))]
    var steps = call.whole("steps", 0)
    if state[0] < 0 or state[1] < 0 or state[2] < 0 or s.p.rank(state[0]) != 2 or steps < 1 or steps > _MOST_WATER:
        return -1
    var bc = call.text("bc", String("periodic"))
    var gravity = s.p.full([1, 1], Float32(call.real("grav", 9.81)))
    var dx = call.real("dx", 1.0)
    var dy = call.real("dy", 1.0)
    var fixed = call.at("dt") >= 0
    var step = s.p.full([1, 1], Float32(call.real("dt", 0.0)))
    var reach = s.p.full([1, 1], Float32(call.real("cfl", 0.45) * min(dx, dy)))
    var time = -1
    for _ in range(steps):  # driver-loop: over the solver's steps, each of which reads the field the one before it left
        if not fixed:
            var speed = s.formula(String("P=where(gt(h,0),h,1); C=where(gt(h,0),sqrt(g*P),0); X=where(gt(h,0),abs(u)/P,0)+C; "
                                         + "Y=where(gt(h,0),abs(v)/P,0)+C; where(ge(X,Y),X,Y)"),
                                  [String("h"), String("u"), String("v"), String("g")], [state[0], state[1], state[2], gravity])
            var most = s.p.reshape(s.p.worst(speed), [1, 1])
            step = s.formula(String("where(gt(m,0),c/where(gt(m,0),m,1),0)"), [String("m"), String("c")], [most, reach])
            time = step if time < 0 else s.p.add(time, step)
        var down = _faces(s, [state[0], state[2], state[1]], 0, bc, gravity)  # (its momentum along the axis is hv)
        var across = _faces(s, state, 1, bc, gravity)
        var by_y = s.p.scale(step, Float32(1.0 / dy))
        var by_x = s.p.scale(step, Float32(1.0 / dx))
        var after = List[Int]()
        for k in range(3):  # small-loop(the depth and the two momenta)
            var first = down[0 if k == 0 else 3 - k]
            var left = s.p.sub(state[k], s.p.mul(by_y, first))
            after.append(s.p.sub(left, s.p.mul(by_x, across[k])))
        state = after^
    if call.output == 3 and time < 0:
        return -1  # (the time a fixed step reaches is no function of the fields)
    var made = time if call.output == 3 else state[call.output]
    _checked(s, made, s.answer)
    return made


# ================================================================================================ Burgers' equation
def _burgers(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The state is the coefficients a_m, b_m of cos and sin of the modes m = 0 .. n / 3; a step takes u^2's back into them:
    a' = (a - c qb) / e, b' = (b + c qa) / e, c = dt k / 2, e = 1 + nu dt k^2, k = 2 pi m / L (pde/pde_body.mojo
    `pde_burgers_point`)."""
    var u = s.arg(String("u0"))
    var steps = call.whole("steps", 0)
    if u < 0 or s.p.rank(u) != 1 or steps < 1 or steps > _MOST_BURGERS:
        return -1
    var n = s.p.dim(u, 0)
    var modes = n // 3 + 1
    if n < 2 or n > _MOST_AXIS:
        return -1
    var mode = s.p.reshape(_counting(s.p, modes), [modes, 1])
    var place = s.p.reshape(_counting(s.p, n), [1, n])
    var length = s.constant(Float64(n))
    var names: List[String] = [String("m"), String("j"), String("n")]
    # (the product m j less its whole turns, exact in float32: the angle is below one turn)
    var angle = String("Q=m*j; T=Q-n*floor((Q+0.5)/n); ")
    var cosines = s.hold(s.formula(angle + "cos(6.283185307179586*T/n)", names, [mode, place, length]))
    var sines = s.hold(s.formula(angle + "sin(6.283185307179586*T/n)", names, [mode, place, length]))
    var share = s.hold(s.formula(String("where(gt(m,0),2,1)/n"), [String("m"), String("n")], [mode, length]))
    var wave: List[String] = [String("m"), String("f"), String("d"), String("v")]
    var given: List[Int] = [mode, s.constant(6.283185307179586 / call.real("length", 6.283185307179586)), s.constant(call.real("dt", 0.0)),
                            s.constant(call.real("viscosity", 0.0))]
    var pull = s.hold(s.formula(String("0.5*d*m*f/(1+v*d*m*m*f*f)"), wave, given))
    var kept = s.hold(s.formula(String("1/(1+v*d*m*m*f*f)"), wave, given))
    var column = s.p.reshape(u, [n, 1])
    var a = s.p.mul(share, s.p.matmul(cosines, column))
    var b = s.p.mul(share, s.p.matmul(sines, column))
    var to_cos = s.p.transpose(cosines)
    var to_sin = s.p.transpose(sines)
    for _ in range(steps):  # driver-loop: over the solver's steps, each of which reads the field the one before it left
        var y = s.p.add(s.p.matmul(to_cos, a), s.p.matmul(to_sin, b))
        var square = s.p.mul(y, y)
        var qa = s.p.mul(share, s.p.matmul(cosines, square))
        var qb = s.p.mul(share, s.p.matmul(sines, square))
        a = s.p.sub(s.p.mul(kept, a), s.p.mul(pull, qb))
        b = s.p.add(s.p.mul(kept, b), s.p.mul(pull, qa))
    var made = s.p.line(s.p.add(s.p.matmul(to_cos, a), s.p.matmul(to_sin, b)))
    _checked(s, made, s.answer)
    return made
