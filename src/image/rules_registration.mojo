# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""REGISTRATIONS AND SURFACE DISTANCES AS THEIR OWN FORMULAS, over autograd/function_rule_state.mojo; answered by
image/rule_rows_image.mojo.

  medimg.register_rigid, register_affine   a fixed schedule of gradient steps on a pyramid of the two images (medimg/reg_body.mojo,
                                           reg_finish.mojo), each step a formula of the images and of the transform before it: the
                                           derivative of the schedule, in fixed and moving, step by step
  medimg.demons_registration               a fixed count of Thirion's steps and the field's smoothing after each, in fixed, moving and
                                           the field it starts from
  medimg.compute_hausdorff_distance,       with the edge voxels of both masks standing, the distance of a voxel at p from the other
  medimg.compute_average_surface_distance  mask's edges is min over their voxels q of |s (p - q)|, s the spacing: in s

THE SCHEDULE HAS NO STOPPING TEST, so the count of its steps is the call's own number. A voxel counts where its mapped place lies inside
the moving image: a decision at every step, as is the demons' threshold. The images are read by the linear interpolation of
ndimage.map_coordinates, whose rule serves the image and the places; a level's image is ndimage.gaussian_filter's, read on the level's
grid.

THE CHECK: where the steps written again do not give the function's answer to 0.002 of its size, the backward is refused in words.
REFUSED in words: more than MOST_STEPS steps over all levels, a volume of more than 4,096 voxels for a surface distance (its pairs are a
table), an empty mask. 'chessboard' and 'taxicab' count elements: the spacing moves nothing there.

CARE: once per node, output and set of shapes. The backward runs the schedule once again, forward and back. State: none. Unsafe memory
operations: none."""
from autograd.function_rule_kit import RuleCall, RULE_GT
from autograd.function_rule_rows import _least, _row
from autograd.function_rule_state import RuleStatement, stated_beside, stated_checked, stated_checked_by_size
from autograd.function_rule_steps import _counting, _spread
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_INT, SCHEMA_VALUE_TEXT

comptime REGISTRATION_RULE = 22308
comptime SURFACE_RULE = 22309

#: the most steps, over all levels, that a rule writes again
comptime MOST_STEPS = 512
comptime _MOST_VOXELS = 4096
comptime _FAR = 1e30


def registration_find(name: String) -> Int:
    """The rule of function `name`, -1 for a function without one here."""
    if name == "medimg.register_rigid" or name == "medimg.register_affine" or name == "medimg.demons_registration":
        return REGISTRATION_RULE
    if name == "medimg.compute_hausdorff_distance" or name == "medimg.compute_average_surface_distance":
        return SURFACE_RULE
    return -1


def registration_words(name: String) -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if name == "medimg.demons_registration":
        return String(". Its rule serves fixed, moving and initial_displacement_field, for at most 512 iterations: the derivative of the "
                      + "steps one by one")
    if name.startswith("medimg.register_"):
        return String(". Its rule serves fixed and moving, for at most 512 steps over all levels: the derivative of the steps one by one")
    if registration_find(name) == SURFACE_RULE:
        return String(". Its rule serves spacing, given as a tensor, for volumes of at most 4096 voxels; the masks are decisions")
    return String("")


def registration_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The formula of the output asked for, -1 where these arguments have none here."""
    if call.complex:
        return -1
    if registration_find(call.name) == SURFACE_RULE:
        return _surfaces(call, s)
    return _demons(call, s) if call.name == "medimg.demons_registration" else _registered(call, s)


# ================================================================================================ the images
def _shaped_line(mut s: RuleStatement, dims: List[Int], axis: Int) raises -> Int:
    """The places along `axis` of an array of extents `dims`, in its shape."""
    var along = List[Int](length=len(dims), fill=1)
    along[axis] = dims[axis]
    return _spread(s.p, s.p.reshape(_counting(s.p, dims[axis]), along), dims)


def _grid(mut s: RuleStatement, dims: List[Int]) raises -> Int:
    """(axes, voxels): each voxel's place, the last axis fastest."""
    var rows = List[Int]()
    for k in range(len(dims)):  # small-loop(at most three axes)
        rows.append(_row(s, _shaped_line(s, dims, k)))
    return s.p.join(rows, 0)


def _at_places(mut s: RuleStatement, image: Int, places: Int, n: Int) raises -> Int:
    """(1, n): the image at `places` (axes, n) by linear interpolation, held at its border."""
    var named: List[String] = [String("order"), String("mode")]
    var values: List[SchemaValue] = [SchemaValue(SCHEMA_VALUE_INT, 1.0, Int64(1), String("")),
                                     SchemaValue(SCHEMA_VALUE_TEXT, 0.0, String("nearest"))]
    var made = s.call_with(String("ndimage.map_coordinates"), [String("input"), String("coordinates")], [image, places], named, values, [n])
    return s.p.reshape(made, [1, n])


def _smoothed(mut s: RuleStatement, image: Int, sigmas: List[Float64]) raises -> Int:
    """The image after a Gaussian of `sigmas`, one an axis (0: the axis is left as it is), its border held."""
    var any = False
    for k in range(len(sigmas)):  # small-loop(the axes)
        any = any or sigmas[k] > 1e-15
    if not any:
        return image
    var named: List[String] = [String("sigma"), String("mode")]
    var values: List[SchemaValue] = [SchemaValue(sigmas.copy()), SchemaValue(SCHEMA_VALUE_TEXT, 0.0, String("nearest"))]
    return s.call_with(String("ndimage.gaussian_filter"), [String("input")], [image], named, values, s.p.dims(image))


def _level(mut s: RuleStatement, image: Int, small: List[Int], sigma: Float64) raises -> Int:
    """medimg/reg_plan.mojo A PYRAMID LEVEL: the smoothed image read on the grid of `small` places an axis."""
    var dims = s.p.dims(image)
    var made = _smoothed(s, image, List[Float64](length=len(dims), fill=sigma))
    var kept = True
    var n = 1
    for k in range(len(dims)):  # small-loop(the axes)
        kept = kept and dims[k] == small[k]
        n *= small[k]
    if kept:
        return made
    var rows = List[Int]()
    for k in range(len(dims)):  # small-loop(the axes)
        var scale = Float64(dims[k]) / Float64(small[k])
        var line = _row(s, _shaped_line(s, small, k))
        rows.append(s.p.add(s.p.scale(line, Float32(scale)), s.p.full([1, 1], Float32(0.5 * scale - 0.5))))
    return s.p.reshape(_at_places(s, made, s.p.join(rows, 0), n), small)


def _slope_along(mut s: RuleStatement, image: Int, axis: Int) raises -> Int:
    """The image's differences along `axis`: half of the two neighbours' apart, one-sided at the ends, 0 on an axis of one place."""
    var n = s.p.dim(image, axis)
    if n < 2:
        return s.p.scale(image, Float32(0))
    var steps = s.p.sub(s.p.narrow(image, axis, 1, n - 1), s.p.narrow(image, axis, 0, n - 1))
    var ends = s.p.add(s.p.pad(steps, axis, 0, 1), s.p.pad(steps, axis, 1, 0))
    return s.p.ends(ends, axis, Float32(1), Float32(0.5), Float32(1))


def _inside(mut s: RuleStatement, places: Int, dims: List[Int]) raises -> Int:
    """(1, n): 1 where a place lies in the image on every axis."""
    var made = -1
    for k in range(len(dims)):  # small-loop(the axes)
        var one = s.formula(String("ge(c,0)*le(c,m)"), [String("c"), String("m")],
                            [s.p.narrow(places, 0, k, 1), s.p.full([1, 1], Float32(dims[k] - 1))])
        made = one if made < 0 else s.p.mul(made, one)
    return s.hold(made)


# ================================================================================================ the transforms
struct _Turned(Copyable, Movable):
    """A transform's matrix (rank, rank) and its slope in each angle."""
    var a: Int
    var slopes: List[Int]

    def __init__(out self, a: Int, var slopes: List[Int]):
        self.a = a
        self.slopes = slopes^


def _rotation(mut s: RuleStatement, axis: Int, angle: Int, slope: Bool) raises -> Int:
    """medimg/reg_finish.mojo `_rot`: the rotation of the plane of the two axes beside `axis`, or its slope in the angle, (3, 3)."""
    var c = s.p.reshape(s.cos(angle), [1])
    var t = s.p.reshape(s.sin(angle), [1])
    var minus = s.p.scale(t, Float32(-1))
    var none = s.p.full([1], Float32(0))
    var cells = List[Int](length=9, fill=none)
    var p = 1 if axis == 0 else 0
    var q = 2 if axis != 2 else 1
    if slope:
        cells[3 * p + p] = minus
        cells[3 * q + q] = minus
        cells[3 * p + q] = s.p.scale(c, Float32(-1))
        cells[3 * q + p] = c
    else:
        cells[3 * axis + axis] = s.p.full([1], Float32(1))
        cells[3 * p + p] = c
        cells[3 * q + q] = c
        cells[3 * p + q] = minus
        cells[3 * q + p] = t
    return s.p.reshape(s.p.join(cells, 0), [3, 3])


def _matrix_of(mut s: RuleStatement, rank: Int, rigid: Bool, main: Int) raises -> _Turned:
    """The matrix of the parameters `main`: an affine transform's own (rank, rank), or a rigid one's angles."""
    if not rigid:
        return _Turned(main, List[Int]())
    if rank == 1:
        return _Turned(s.p.full([1, 1], Float32(1)), List[Int]())
    if rank == 2:
        var c = s.p.reshape(s.cos(main), [1])
        var t = s.p.reshape(s.sin(main), [1])
        var less = s.p.scale(t, Float32(-1))
        var back = s.p.scale(c, Float32(-1))
        var slope = s.p.reshape(s.p.join([less, back, c, less], 0), [2, 2])
        return _Turned(s.p.reshape(s.p.join([c, less, t, c], 0), [2, 2]), [slope])
    var angles: List[Int] = [s.p.narrow(main, 0, 0, 1), s.p.narrow(main, 0, 1, 1), s.p.narrow(main, 0, 2, 1)]
    var x = _rotation(s, 0, angles[0], False)
    var y = _rotation(s, 1, angles[1], False)
    var z = _rotation(s, 2, angles[2], False)
    var zx = s.p.matmul(z, x)
    var slopes: List[Int] = [s.p.matmul(s.p.matmul(z, _rotation(s, 0, angles[0], True)), y), s.p.matmul(zx, _rotation(s, 1, angles[1], True)),
                             s.p.matmul(s.p.matmul(_rotation(s, 2, angles[2], True), x), y)]
    return _Turned(s.p.matmul(zx, y), slopes^)


def _numbers_of(call: RuleCall, name: String, var default: List[Float64]) -> List[Float64]:
    """A list setting's numbers, or the reference's own."""
    var at = call.at(name)
    if at < 0:
        return default^
    if len(call.values[at].numbers) == 0:
        return [call.values[at].number]
    return call.values[at].numbers.copy()


def _constants(mut s: RuleStatement, numbers: List[Float64]) raises -> Int:
    """(numbers, 1)"""
    var cells = List[Int]()
    for k in range(len(numbers)):  # small-loop(at most three numbers)
        cells.append(s.constant(numbers[k]))
    return s.p.reshape(s.p.join(cells, 0), [len(numbers), 1])


def _registered(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var fixed = s.arg(String("fixed"))
    var moving = s.arg(String("moving"))
    if fixed < 0 or moving < 0 or call.output > 3:
        return -1
    var rank = s.p.rank(fixed)
    if rank < 1 or rank > 3 or s.p.rank(moving) != rank:
        return -1
    var shrinks = _numbers_of(call, String("shrink_factors"), [4.0, 2.0, 1.0])
    var sigmas = _numbers_of(call, String("smoothing_sigmas"), [2.0, 1.0, 0.0])
    var iterations = call.whole("number_of_iterations", 100)
    if len(sigmas) != len(shrinks) or len(shrinks) * iterations > MOST_STEPS:
        return -1
    var rate = Float32(call.real("learning_rate", 1.0))
    var rigid = call.name == "medimg.register_rigid"
    var alike = call.text("metric", String("mean_squares")) == "correlation"
    var nf = s.p.dims(fixed)
    var nm = s.p.dims(moving)
    # the angles' and the matrix' share of a step: 1 over the mean of (n^2 - 1) / 12
    var spread = 0.0
    var middles = List[Float64]()
    for k in range(rank):  # small-loop(the axes)
        spread += (Float64(nf[k]) * Float64(nf[k]) - 1.0) / 12.0 / Float64(rank)
        middles.append(0.5 * Float64(nf[k] - 1))
    var turn_rate = Float32(Float64(rate) * (1.0 / spread if spread > 0.0 else 1.0))
    var middle = _constants(s, middles)
    var angles = 0 if rank < 2 else (1 if rank == 2 else 3)
    var main = s.p.full([max(angles, 1)], Float32(0)) if rigid else s.p.pattern(rank, 0)
    var shift = s.p.full([rank, 1], Float32(0))
    var values = List[Int]()
    var history = List[Int]()
    for level in range(len(shrinks)):  # small-loop(at most eight levels)
        var small = List[Int]()
        var small_moving = List[Int]()
        var n = 1
        var per_fixed = List[Float64]()  # (a level's step in the full image, and where its first place lies)
        var first_fixed = List[Float64]()
        var per_moving = List[Float64]()
        var first_moving = List[Float64]()
        for k in range(rank):  # small-loop(the axes)
            small.append(max(1, nf[k] // Int(shrinks[level])))
            small_moving.append(max(1, nm[k] // Int(shrinks[level])))
            n *= small[k]
            per_fixed.append(Float64(nf[k]) / Float64(small[k]))
            first_fixed.append(0.5 * per_fixed[k] - 0.5 - middles[k])
            var step = Float64(nm[k]) / Float64(small_moving[k])
            per_moving.append(1.0 / step)
            first_moving.append(0.5 * step - 0.5)
        var still = _row(s, _level(s, fixed, small, sigmas[level]))  # (1, n)
        var image = _level(s, moving, small_moving, sigmas[level])
        var slopes = List[Int]()
        for k in range(rank):  # small-loop(the axes)
            slopes.append(_slope_along(s, image, k))
        # the level's places in the full fixed image, from its centre: (rank, n)
        var places = s.p.add(s.p.mul(_grid(s, small), _constants(s, per_fixed)), _constants(s, first_fixed))
        var inverse = _constants(s, per_moving)
        var start = _constants(s, first_moving)
        var last = s.p.full([1], Float32(0))
        for _ in range(iterations):  # small-loop(the schedule's steps: at most MOST_STEPS in all)
            var turned = _matrix_of(s, rank, rigid, main)
            var mapped = s.p.add(s.p.add(s.p.matmul(turned.a, places), middle), shift)
            var there = s.p.mul(s.p.sub(mapped, start), inverse)
            var counts = _inside(s, there, small_moving)
            var m = _at_places(s, image, there, n)
            var rows = List[Int]()
            for k in range(rank):  # small-loop(the axes)
                rows.append(s.p.scale(_at_places(s, slopes[k], there, n), Float32(per_moving[k])))
            var h = s.p.join(rows, 0)  # (rank, n)
            var some = s.hold(s.p.sum(counts, [1]))
            var made = _step_of(s, alike, still, m, h, places, counts, some)
            last = made[2]
            history.append(last)
            var push = made[0]
            if not rigid:
                main = s.p.sub(main, s.p.scale(push, turn_rate))
            elif angles > 0:
                var pushes = List[Int]()
                for k in range(angles):  # small-loop(at most three angles)
                    pushes.append(s.total(s.p.mul(push, turned.slopes[k])))
                main = s.p.sub(main, s.p.scale(s.p.join(pushes, 0), turn_rate))
            shift = s.p.sub(shift, s.p.scale(made[1], rate))
        values.append(last)
    var made: Int
    if call.output == 2:
        made = s.p.join(values, 0)
    elif call.output == 3:
        if len(history) == 0:
            return -1
        made = s.p.join(history, 0)
    else:
        var a = _matrix_of(s, rank, rigid, main).a
        made = a if call.output == 0 else s.p.sub(s.p.add(middle, shift), s.p.matmul(a, middle))
    made = s.p.line(made)
    stated_checked_by_size(s, made, s.answer)
    return stated_beside(s, made)


def _step_of(mut s: RuleStatement, alike: Bool, f: Int, m: Int, h: Int, places: Int, counts: Int, some: Int) raises -> List[Int]:
    """medimg/reg_finish.mojo `mi_metric_grad`: the metric's slope in the matrix (rank, rank) and in the shift (rank, 1), 0 where no
    voxel counts, and the metric [1]."""
    var turned = s.p.transpose(places)
    var full = s.p.full([1, 1], Float32(1))
    var any = s.p.compare(RULE_GT, some, s.p.full([1, 1], Float32(0)))
    var count = s.p.pick(any, some, full)
    if not alike:
        var apart = s.p.mul(s.p.sub(m, f), counts)
        var pulled = s.p.mul(h, apart)
        var each = s.p.div(s.p.full([1, 1], Float32(2)), count)
        var value = s.p.div(s.p.sum(s.p.mul(apart, apart), [1]), count)
        return [s.p.mul(s.p.matmul(pulled, turned), each), s.p.mul(s.p.sum(pulled, [1]), each), s.p.line(value)]
    var mf = s.p.div(s.p.sum(s.p.mul(f, counts), [1]), count)
    var mm = s.p.div(s.p.sum(s.p.mul(m, counts), [1]), count)
    var df = s.p.mul(s.p.sub(f, mf), counts)
    var dm = s.p.mul(s.p.sub(m, mm), counts)
    var sff = s.p.sum(s.p.mul(df, df), [1])
    var smm = s.p.sum(s.p.mul(dm, dm), [1])
    var sfm = s.p.sum(s.p.mul(df, dm), [1])
    var good = s.hold(s.p.compare(RULE_GT, s.p.mul(sff, smm), s.p.full([1, 1], Float32(0))))
    var names: List[String] = [String("g"), String("a"), String("b"), String("c")]
    var given: List[Int] = [good, sff, smm, sfm]
    var first = s.formula(String("where(g,0-2*c/where(g,a*b,1),0)"), names, given)
    var second = s.formula(String("where(g,2*c*c/where(g,a*b*b,1),0)"), names, given)
    # (the sums of f and m less their means: the same numbers as the sums less the means' share, and nearer in float32)
    var weight = s.p.add(s.p.mul(df, first), s.p.mul(dm, second))
    var pulled = s.p.mul(h, weight)
    var value = s.formula(String("where(g,0-c*c/where(g,a*b,1),0)"), names, given)
    return [s.p.matmul(pulled, turned), s.p.sum(pulled, [1]), s.p.line(value)]


# ================================================================================================ the demons
def _demons(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var fixed = s.arg(String("fixed"))
    var moving = s.arg(String("moving"))
    var iterations = call.whole("number_of_iterations", 50)
    if fixed < 0 or moving < 0 or call.output != 0 or iterations > MOST_STEPS:
        return -1
    var dims = s.p.dims(fixed)
    var rank = len(dims)
    var n = s.p.shapes[fixed].count()
    if rank < 1 or rank > 3 or s.p.shapes[moving].count() != n:
        return -1
    var given = _numbers_of(call, String("standard_deviations"), [1.0])
    var sigmas: List[Float64] = [0.0]  # (the field's own axis is not smoothed)
    for k in range(rank):  # small-loop(the axes)
        sigmas.append(given[k] if len(given) >= rank and len(given) > 1 else given[0])
    var whole = dims.copy()
    whole.insert(0, rank)
    var slopes = List[Int]()
    for k in range(rank):  # small-loop(the axes)
        slopes.append(_row(s, _slope_along(s, fixed, k)))
    var slope = s.p.join(slopes, 0)  # (rank, n)
    var steep = s.p.sum(s.p.mul(slope, slope), [0])
    var still = _row(s, fixed)
    var grid = _grid(s, dims)
    var start = s.arg(String("initial_displacement_field"))
    var field = s.p.reshape(start, [rank, n]) if start >= 0 else s.p.full([rank, n], Float32(0))
    for _ in range(iterations):  # small-loop(the schedule's steps: at most MOST_STEPS)
        var there = s.p.add(grid, field)
        var counts = _inside(s, there, dims)
        var speed = s.p.mul(s.p.sub(still, _at_places(s, moving, there, n)), counts)
        var under = s.p.add(steep, s.p.mul(speed, speed))
        var live = s.hold(s.formula(String("c*(1-lt(d,1e-9))"), [String("c"), String("d")], [counts, under]))
        var step = s.formula(String("where(l,v/where(l,d,1),0)"), [String("l"), String("v"), String("d")], [live, speed, under])
        field = s.p.add(field, s.p.mul(slope, step))
        field = s.p.reshape(_smoothed(s, s.p.reshape(field, whole), sigmas), [rank, n])
    var made = s.p.reshape(field, whole)
    stated_checked_by_size(s, made, s.answer)
    return stated_beside(s, made)


# ================================================================================================ the surfaces
def _edges(mut s: RuleStatement, mask: Int, volumes: Int, dims: List[Int]) raises -> Int:
    """(volumes, n): the voxels of each mask that an erosion by the face-connected cross takes away, the border counting as outside."""
    var shape = dims.copy()
    shape.insert(0, volumes)
    var full = s.p.reshape(mask, shape)
    var kept = full
    for k in range(len(dims)):  # small-loop(the axes)
        if dims[k] < 2:
            kept = s.p.scale(kept, Float32(0))  # (both neighbours are outside)
            continue
        kept = s.p.mul(kept, s.p.mul(s.p.pad(s.p.pad(full, k + 1, -1, 0), k + 1, 0, 1), s.p.pad(s.p.pad(full, k + 1, 0, -1), k + 1, 1, 0)))
    return s.hold(s.p.reshape(s.p.sub(full, kept), [volumes, s.p.shapes[mask].count() // volumes]))


def _surfaces(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var spacing = s.arg(String("spacing"))
    var mine = s.arg(String("y_pred"))
    var other = s.arg(String("y"))
    if spacing < 0 or mine < 0 or other < 0 or call.output != 0 or s.p.rank(mine) < 3 or s.p.rank(mine) > 5:
        return -1
    if call.text("distance_metric", String("euclidean")) != "euclidean":
        # (they count elements: the spacing moves nothing, and that is said; the masks are refused by their names)
        return s.p.add(s.p.line(s.answer), s.p.scale(s.total(spacing), Float32(0)))
    var shape = s.p.dims(mine)
    var batch = shape.pop(0)
    var channels = shape.pop(0)
    var rank = len(shape)
    var n = 1
    for k in range(rank):  # small-loop(the axes)
        n *= shape[k]
    var first = 0 if call.truth("include_background", False) or channels < 2 else 1
    var classes = channels - first
    var volumes = batch * classes
    if n > _MOST_VOXELS or volumes * n * n > 67108864 or s.p.shapes[mine].count() != s.p.shapes[other].count():
        return -1
    if call.out_shape.count() != volumes:
        return -1
    var whole: List[Int] = [batch, channels, n]
    var a = _edges(s, s.p.narrow(s.p.reshape(mine, whole), 1, first, classes), volumes, shape)
    var b = _edges(s, s.p.narrow(s.p.reshape(other, whole), 1, first, classes), volumes, shape)
    var scale = s.p.shapes[spacing].count()
    if scale != 1 and scale != rank:
        return -1
    var places = s.p.mul(_grid(s, shape), s.p.reshape(spacing, [scale, 1]))  # (rank, n)
    var gaps = s.p.sub(s.p.reshape(places, [rank, n, 1]), s.p.reshape(places, [rank, 1, n]))
    var squares = s.p.reshape(s.p.sum(s.p.mul(gaps, gaps), [0]), [1, n, n])
    var to_other = _side(s, squares, a, b, volumes, n)  # (volumes, n): each voxel's distance from the other mask's edges
    var many = s.p.sum(a, [1])
    var hausdorff = call.name == "medimg.compute_hausdorff_distance"
    var made: Int
    if hausdorff:
        made = _reached(call, s, to_other, a, many, n)
        if not call.truth("directed", False):
            made = s.most_of(made, _reached(call, s, _side(s, squares, b, a, volumes, n), b, s.p.sum(b, [1]), n))
    else:
        var total = s.p.sum(s.p.mul(to_other, a), [1])
        if call.truth("symmetric", False):
            total = s.p.add(total, s.p.sum(s.p.mul(_side(s, squares, b, a, volumes, n), b), [1]))
            many = s.p.add(many, s.p.sum(b, [1]))
        made = s.p.div(total, many)
    made = s.p.line(made)
    stated_checked(s, made, s.answer)
    return made


def _side(mut s: RuleStatement, squares: Int, own: Int, other: Int, volumes: Int, n: Int) raises -> Int:
    """The distance of every voxel from the nearest of the voxels `other`, 0 at the voxels that are not `own`."""
    var far = s.p.full([1, 1, 1], Float32(_FAR))
    var reach = s.p.pick(s.p.reshape(other, [volumes, 1, n]), squares, far)
    var least = s.p.reshape(_least(s, reach, [2]), [volumes, n])
    return s.formula(String("where(o*gt(q,0),sqrt(where(gt(q,0),q,1)),0)"), [String("o"), String("q")], [own, least])


def _reached(call: RuleCall, mut s: RuleStatement, distances: Int, own: Int, many: Int, n: Int) raises -> Int:
    """(volumes, 1): the greatest of the edge voxels' distances, or their percentile (torch.quantile's place between two of them)."""
    if call.at("percentile") < 0:
        return s.p.largest(distances, [1])
    var share = call.real("percentile", 0.0) / 100.0
    # (the other voxels go before all: a voxel's distance is never below 0)
    var ordered = s.sorted(s.p.pick(own, distances, s.p.full([1, 1], Float32(-1))))
    var names: List[String] = [String("m"), String("q"), String("n")]
    var given: List[Int] = [many, s.constant(share), s.constant(Float64(n))]
    var low = s.hold(s.formula(String("n-m+floor(q*(m-1))"), names, given))
    var part = s.hold(s.formula(String("q*(m-1)-floor(q*(m-1))"), names, given))
    var high = s.hold(s.formula(String("where(lt(l+1,n),l+1,l)"), [String("l"), String("n")], [low, given[2]]))
    var below = s.picked(ordered, low)
    return s.p.add(below, s.p.mul(part, s.p.sub(s.picked(ordered, high), below)))
