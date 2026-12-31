# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE TYPED ENTRY OF scipy.spatial's POINT FUNCTIONS AND DISTANCE CHECKS (lane w804, 2026-12-23): the table
"mojolearn.spatial.points.v1", beside spatial/distance_fn_entry.mojo and routed with it
(spatial/function_rows_distance.mojo), for core/schema/functions/spatial_points.json and spatial_checks.json.

  op 0 minkowski_distance_p, 1 minkowski_distance   arrays 0 x, 1 y; float 0 p. Field distance (float64)
  op 2 geometric_slerp                              arrays 0 start, 1 end, 2 t; float 0 tol. Field path
  op 3 directed_hausdorff                           arrays 0 u, 1 v. Fields d, index_1, index_2
  op 4 is_valid_dm, 5 is_valid_y                    array 0; float 0 tol; ints 40 throw, 41 warning, 42 the name's bytes.
                                                    Field valid
  op 6 num_obs_dm, 7 num_obs_y                      array 0. Field n
  op 8 rectangle, 9 rectangle_volume                arrays 0 maxes, 1 mins. Fields maxes, mins, bounds; volume (lane w807:
                                                    scipy.spatial.Rectangle's constructor and methods, the functions its
                                                    object calls, core/schema/functions/spatial_rectangle.json)
  op 10 rectangle_split                             the same; int 40 d, float 0 split. Fields less_maxes, less_mins,
                                                    greater_maxes, greater_mins
  op 11 rectangle_min_distance_point, 12 max        the same and array 2 x; float 0 p. Field distance
  op 13 rectangle_min_distance_rectangle, 14 max    the same and array 2 other (the other's bounds); float 0 p. Field distance
  addresses 0 .. 2 the arrays (float64), 3 the name; ints 9 k array k's rank,
  9 k + 1 .. 9 k + 8 its extents, 43 + k its dtype word (float64; core/device_write.mojo DEVICE_ARRAY_BIT where the array is
  lent on the device: x and y, t, u and v, a matrix to check; 0 for an array the entry reads on the host)

ON THE DEVICE (lane w891). An array lent where it lies is read there and the points' answers are RESULT device fields; a
distance of two sets, a check and a count are numbers of the host. A rectangle whose bounds lie on the device is made and
asked there (`_rectangle_lent`, spatial/box_lent.mojo).

WHERE. The distances of points (ops 0, 1, 11 .. 14), the points of an arc (op 2) and the directed Hausdorff distance
(op 3) are spatial/points_cells.mojo's items on this library's column: a thread an item on a GPU, the same item over the
host's cores, on float64 words, the same bits everywhere (lane w807; they were host loops on every library, with a notice
on a GPU one, which is gone with them). What is made here for them is parameter-sized: a rectangle's own few numbers (ops
8 .. 10, and the gap of two rectangles), loops over the coordinates of one point; an arc's two directions are an item too. The rows of a
distance matrix to check (ops 4, 6) are spatial/matrix_check.mojo's items on the same column; ops 5 and 7 read a shape.
CARE: once per call; nothing is allocated in a loop, and a matrix to check is read where the caller has it. No state."""
from std.math import sqrt
from checks.numerics import _nd_inf, identical_mul64
from core.d64_words import dv, dw
from core.device_lent import LentAnswers
from core.device_write import on_device
from core.lent_wide import LentWide
from core.fn_entry_kit import (
    FN_F64, FN_U8, FnArray, FnF64Ptr, FnIntPtr, FnResult, field_i64, fn_array, fn_numbers, fn_shape_text, fn_text,
)
from core.host_parallel import host_parallelize
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.result_store import ResultArray
from spatial.box_lent import BOX_BOUNDS, BOX_WORDS, box_answers, box_gap, box_lent, box_split, box_volume
from spatial.matrix_check import MARK_DIAGONAL, MARK_UNEVEN, matrix_marks
from spatial.points_cells import (
    ARC_ANTIPODES, ARC_OFF, ArcEnds, POINTS_ANSWER_STAYS, POINTS_BOX_FAR, POINTS_BOX_NEAR, POINTS_GREATEST, POINTS_PAIR,
    POINTS_POWERS, POINTS_SQUARES, POINTS_SUM, POINTS_X_LENT, POINTS_Y_LENT, hausdorff_fold, points_fold, slerp_fold,
)

comptime POINTS_FN_ABI = "mojolearn.spatial.points.v1"
comptime POINTS_FN_OPERATION_COUNT = 15
comptime POINTS_FN_OPERATIONS = "0 minkowski_distance_p -;1 minkowski_distance -;2 geometric_slerp -;3 directed_hausdorff -;4 is_valid_dm -;5 is_valid_y -;6 num_obs_dm -;7 num_obs_y -;8 rectangle -;9 rectangle_volume -;10 rectangle_split -;11 rectangle_min_distance_point -;12 rectangle_max_distance_point -;13 rectangle_min_distance_rectangle -;14 rectangle_max_distance_rectangle -"
comptime POINTS_FN_ADDRESSES = 4
comptime POINTS_FN_INTS = 48
comptime POINTS_FN_FLOATS = 1

comptime PT_MINKOWSKI_P = 0
comptime PT_MINKOWSKI = 1
comptime PT_SLERP = 2
comptime PT_HAUSDORFF = 3
comptime PT_VALID_DM = 4
comptime PT_VALID_Y = 5
comptime PT_NUM_OBS_DM = 6
comptime PT_NUM_OBS_Y = 7
# lane w807: scipy.spatial.Rectangle, the functions its object calls
comptime PT_RECTANGLE = 8
comptime PT_RECT_VOLUME = 9
comptime PT_RECT_SPLIT = 10
comptime PT_RECT_NEAR_POINT = 11
comptime PT_RECT_FAR_POINT = 12
comptime PT_RECT_NEAR_RECT = 13
comptime PT_RECT_FAR_RECT = 14


def _array(a: FnIntPtr, q: FnIntPtr, k: Int) raises -> FnArray:
    return fn_array(a, q, k, 9 * k, 43 + k)


def _put(mut made: FnResult, which: Int, values: List[Float64], shape: List[Int]) raises:
    var dst = FnF64Ptr(unsafe_from_address=made.alloc(which, shape))
    for i in range(len(values)):  # small-loop(one answer's words, once per call)
        dst[unsafe_offset=i] = values[i]


def _one(name: String) -> FnResult:
    return FnResult([name.copy()], [FN_F64])


# ---------------------------------------------------------------- minkowski_distance


def _steps(dims: List[Int], rank: Int) -> List[Int]:
    """The step of each of `rank` broadcast axes over an array of `dims` (0: its one value for the whole axis)."""
    var made = List[Int](length=rank, fill=0)
    var step = 1
    for k in range(len(dims)):  # small-loop(at most 8 axes)
        var axis = len(dims) - 1 - k
        made[rank - 1 - k] = step if dims[axis] != 1 else 0
        step *= dims[axis]
    return made^


def _minkowski(a: FnIntPtr, q: FnIntPtr, p: Float64, root: Bool) raises -> FnResult:
    """The p-th power of the distance of the points along the last axes of x and y, NumPy's broadcast; or the distance."""
    var x = _array(a, q, 0)
    var y = _array(a, q, 1)
    if not (p > 0.0):
        raise Error("ValueError: mojolearn.spatial.minkowski_distance: p must be positive, got " + String(p))
    var rank = max(x.rank(), y.rank())
    if x.rank() == 0 or y.rank() == 0:
        raise Error("ValueError: mojolearn.spatial.minkowski_distance: x and y must have at least one axis")
    var shape = List[Int]()
    for k in range(rank):  # small-loop(at most 8 axes)
        var nx = x.dims[k - rank + x.rank()] if k >= rank - x.rank() else 1
        var ny = y.dims[k - rank + y.rank()] if k >= rank - y.rank() else 1
        if nx != ny and nx != 1 and ny != 1:
            raise Error("ValueError: operands could not be broadcast together with shapes " + fn_shape_text(x.dims) + " "
                        + fn_shape_text(y.dims))
        shape.append(ny if nx == 1 else nx)
    _few_enough(x.count(), y.count())
    var plan = _plan(shape, _steps(x.dims, rank), _steps(y.dims, rank))
    var d = shape.pop()
    var count = 1
    for k in range(rank - 1):  # small-loop(at most 7 axes)
        count *= shape[k]
    # lane w807: the fold of each pair is spatial/points_cells.mojo's, a thread a pair on a GPU column and the same item
    # over the host's cores (it stood here as a host loop for every library); the answer is written where it is kept
    var made = _one(String("distance"))
    var lent = _lent_pair(x, y)
    var kept = LentAnswers(lent != 0 and len(shape) > 0)  # (one number is the host's)
    var dst = kept.alloc(made, 0, shape)
    points_fold(POINTS_PAIR, _mode_of(p), count, rank, d, dw(p), dw(1.0 / p), root, plan, x.address, x.count(),
                y.address, y.count(), dst, lent | (POINTS_ANSWER_STAYS if kept.there else 0))
    kept.give(made)
    return made^


def _lent_pair(x: FnArray, y: FnArray) -> Int:
    """Which of x and y a run reads in device memory (spatial/points_cells.mojo POINTS_*)."""
    return (POINTS_X_LENT if on_device(x.dtype) else 0) | (POINTS_Y_LENT if on_device(y.dtype) else 0)


def _mode_of(p: Float64) -> Int:
    """Which sum a norm's order asks for (spatial/points_cells.mojo's MODE)."""
    if p == Float64(_nd_inf()):
        return POINTS_GREATEST
    if p == 1.0:
        return POINTS_SUM
    if p == 2.0:
        return POINTS_SQUARES
    return POINTS_POWERS


def _few_enough(nx: Int, ny: Int) raises:
    """The fold's plan counts an array's elements in int32 words."""
    if nx > 2147483647 or ny > 2147483647:
        raise Error("ValueError: mojolearn.spatial: an array of more than 2147483647 numbers is not supported here")


def _plan(shape: List[Int], sx: List[Int], sy: List[Int]) -> List[Int32]:
    """spatial/points_cells.mojo's plan: the broadcast shape, x's steps, y's steps."""
    var plan = List[Int32](capacity=3 * len(shape))
    for k in range(len(shape)):  # small-loop(at most 8 axes)
        plan.append(Int32(shape[k]))
    for k in range(len(sx)):  # small-loop(at most 8 axes)
        plan.append(Int32(sx[k]))
    for k in range(len(sy)):  # small-loop(at most 8 axes)
        plan.append(Int32(sy[k]))
    return plan^


# ---------------------------------------------------------------- Rectangle (lane w807; scipy/spatial/_kdtree.py)


@always_inline
def _np_greater(a: Float64, b: Float64) -> Float64:
    """NumPy's maximum of two numbers: a NaN when either is one."""
    if a != a:
        return a
    if b != b:
        return b
    return a if a >= b else b


@always_inline
def _np_lesser(a: Float64, b: Float64) -> Float64:
    if a != a:
        return a
    if b != b:
        return b
    return a if a <= b else b


def _box_size(xt: FnArray, xl: FnArray) raises -> Int:
    """How many coordinates the maxes and the mins have, their shapes admitted."""
    if xt.rank() != 1 or xl.rank() != 1 or xt.count() != xl.count():
        raise Error("ValueError: mojolearn.spatial.Rectangle: maxes and mins must be one-dimensional and of one length, "
            + "got shapes " + fn_shape_text(xt.dims) + " and " + fn_shape_text(xl.dims))
    return xt.count()


def _box(a: FnIntPtr, q: FnIntPtr) raises -> List[Float64]:
    """The Rectangle of the arrays 0 (maxes) and 1 (mins) as SciPy's constructor holds it (`_ordered`)."""
    var xt = _array(a, q, 0)
    var xl = _array(a, q, 1)
    var m = _box_size(xt, xl)
    return _ordered(fn_numbers(xt.address, m), fn_numbers(xl.address, m))


def _other_size(x: FnArray) raises -> Int:
    if x.rank() != 2 or x.dims[0] != 2:
        raise Error("ValueError: mojolearn.spatial.Rectangle: other takes a Rectangle, or its bounds: the maxes and the "
            + "mins as two rows, got shape " + fn_shape_text(x.dims))
    return x.dims[1]


def _other_box(a: FnIntPtr, q: FnIntPtr) raises -> List[Float64]:
    """The other Rectangle, array 2: its maxes and its mins, the two rows of a rectangle's `bounds` (`_ordered`)."""
    var x = _array(a, q, 2)
    var m = _other_size(x)
    var rows = fn_numbers(x.address, 2 * m)
    var highs = List[Float64](capacity=m)
    var lows = List[Float64](capacity=m)
    for k in range(m):  # small-loop(a rectangle's coordinates)
        highs.append(rows[k])
        lows.append(rows[m + k])
    return _ordered(highs, lows)


def _ordered(highs: List[Float64], lows: List[Float64]) -> List[Float64]:
    """A rectangle's words here: m lows, then m highs, each the lesser and the greater of the two given a coordinate."""
    var m = len(highs)
    var box = List[Float64](capacity=2 * m)
    for k in range(m):  # small-loop(a rectangle's coordinates)
        box.append(_np_lesser(highs[k], lows[k]))
    for k in range(m):  # small-loop(a rectangle's coordinates)
        box.append(_np_greater(highs[k], lows[k]))
    return box^


def _repeated(box: List[Float64], m: Int) -> List[Float64]:
    """The rectangle of m axes that has the one interval of `box` along each."""
    var made = List[Float64](length=2 * m, fill=box[0])
    for k in range(m, 2 * m):  # small-loop(a rectangle's coordinates)
        made[k] = box[1]
    return made^


def _p_admit(p: Float64) raises:
    if not (p > 0.0):
        raise Error("ValueError: mojolearn.spatial.minkowski_distance: p must be positive, got " + String(p))


def _rectangle(operation: Int, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises -> FnResult:
    """`scipy.spatial.Rectangle`'s constructor and methods, as the functions its object calls (module note)."""
    var box = _box(a, q)
    var m = len(box) // 2
    if operation == PT_RECTANGLE:
        var made = FnResult([String("maxes"), String("mins"), String("bounds")], [FN_F64, FN_F64, FN_F64])
        var highs = List[Float64](capacity=m)
        var lows = List[Float64](capacity=m)
        for k in range(m):  # small-loop(a rectangle's coordinates)
            lows.append(box[k])
            highs.append(box[m + k])
        _put(made, 0, highs, [m])
        _put(made, 1, lows, [m])
        # (the rectangle as one array, what a method that takes another Rectangle is given: lane w819)
        highs.extend(lows^)
        _put(made, 2, highs, [2, m])
        return made^
    if operation == PT_RECT_VOLUME:
        var volume = 1.0
        for k in range(m):  # small-loop(a rectangle's coordinates, in order: NumPy's prod)
            volume = identical_mul64(volume, box[m + k] - box[k])
        var made = _one(String("volume"))
        var none = List[Int]()
        var value: List[Float64] = [volume]
        _put(made, 0, value, none)
        return made^
    if operation == PT_RECT_SPLIT:
        var axis = _split_axis(q[unsafe_offset=40], m)
        var cut = f[unsafe_offset=0]
        var made = _split_result()
        var less_top = List[Float64](capacity=m)
        var less_low = List[Float64](capacity=m)
        var more_top = List[Float64](capacity=m)
        var more_low = List[Float64](capacity=m)
        for k in range(m):  # small-loop(a rectangle's coordinates): Rectangle(mins, mid), Rectangle(mid, maxes)
            var middle_top = cut if k == axis else box[m + k]
            var middle_low = cut if k == axis else box[k]
            less_top.append(_np_greater(box[k], middle_top))
            less_low.append(_np_lesser(box[k], middle_top))
            more_top.append(_np_greater(middle_low, box[m + k]))
            more_low.append(_np_lesser(middle_low, box[m + k]))
        _put(made, 0, less_top, [m])
        _put(made, 1, less_low, [m])
        _put(made, 2, more_top, [m])
        _put(made, 3, more_low, [m])
        return made^
    var p = f[unsafe_offset=0]
    _p_admit(p)
    var made = _one(String("distance"))
    if operation == PT_RECT_NEAR_POINT or operation == PT_RECT_FAR_POINT:
        _box_points(operation, a, q, p, m, Int(box.unsafe_ptr()), False, made)
        _ = len(box)  # (read through its address until here)
        return made^
    # the two rectangles' gap a coordinate, then its norm against zeros, as SciPy takes it
    var other = _other_box(a, q)
    var theirs = len(other) // 2
    if theirs != m:  # (NumPy's broadcast: one interval stands for every axis)
        _boxes_broadcast(m, theirs)
        if m == 1:
            box = _repeated(box, theirs)
            m = theirs
        else:
            other = _repeated(other, m)
    var gap = List[Float64](capacity=m)
    for k in range(m):  # small-loop(a rectangle's coordinates)
        if operation == PT_RECT_NEAR_RECT:
            gap.append(_np_greater(0.0, _np_greater(box[k] - other[m + k], other[k] - box[m + k])))
        else:
            gap.append(_np_greater(box[m + k] - other[k], other[m + k] - box[k]))
    var none = List[Int]()
    var dst = made.alloc(0, none)
    _gap_norm(p, m, Int(gap.unsafe_ptr()), dst, 0)
    _ = len(gap)  # (read through its address until here)
    return made^


def _split_axis(given: Int, m: Int) raises -> Int:
    if given < -m or given >= m:
        raise Error("IndexError: index " + String(given) + " is out of bounds for axis 0 with size " + String(m))
    return given + m if given < 0 else given


def _split_result() -> FnResult:
    return FnResult([String("less_maxes"), String("less_mins"), String("greater_maxes"), String("greater_mins")],
                    [FN_F64, FN_F64, FN_F64, FN_F64])


def _boxes_broadcast(m: Int, theirs: Int) raises:
    if theirs != m and theirs != 1 and m != 1:
        var own: List[Int] = [m]
        var others: List[Int] = [theirs]
        raise Error("ValueError: operands could not be broadcast together with shapes " + fn_shape_text(own) + " "
                    + fn_shape_text(others))


def _gap_norm(p: Float64, m: Int, gap: Int, dst: Int, lent: Int) raises:
    """The norm of the m gaps at `gap`, against zeros; `lent`: `points_fold`'s."""
    var zeros = List[Float64](length=m, fill=0.0)
    var plan: List[Int32] = [Int32(m), Int32(1), Int32(1)]
    points_fold(POINTS_PAIR, _mode_of(p), 1, 1, m, dw(p), dw(1.0 / p), True, plan, Int(zeros.unsafe_ptr()), m, gap, m, dst,
                lent)
    _ = len(zeros)  # (read through its address until here)


def _box_points(operation: Int, a: FnIntPtr, q: FnIntPtr, p: Float64, m: Int, box: Int, there: Bool,
                mut made: FnResult) raises:
    """The distances of the points of array 2 to the rectangle of m coordinates whose lows and highs are the 2 m words at
    `box`; `there`: they lie on the device, and the answer stays there."""
    var x = _array(a, q, 2)
    var dims = x.dims.copy()
    if len(dims) == 0:
        dims.append(1)
    var rank = len(dims)
    var last = dims[rank - 1]
    if last != m and last != 1 and m != 1:
        var own: List[Int] = [m]
        raise Error("ValueError: operands could not be broadcast together with shapes " + fn_shape_text(own) + " "
                    + fn_shape_text(x.dims))
    _few_enough(x.count(), 2 * m)
    var d = max(m, last)
    var shape = dims.copy()
    shape[rank - 1] = m  # (where the box's highs begin: spatial/points_cells.mojo's plan)
    var box_steps = List[Int](length=rank, fill=0)
    box_steps[rank - 1] = 1 if m == d else 0
    var plan = _plan(shape, _steps(dims, rank), box_steps)
    _ = shape.pop()
    var count = 1
    for k in range(rank - 1):  # small-loop(at most 7 axes)
        count *= shape[k]
    var kept = LentAnswers(there or on_device(x.dtype))
    var lent = ((POINTS_X_LENT if on_device(x.dtype) else 0) | (POINTS_Y_LENT if there else 0)
                | (POINTS_ANSWER_STAYS if kept.there else 0))
    var dst = kept.alloc(made, 0, shape)
    points_fold(POINTS_BOX_NEAR if operation == PT_RECT_NEAR_POINT else POINTS_BOX_FAR, _mode_of(p), count, rank, d,
                dw(p), dw(1.0 / p), True, plan, x.address, x.count(), box, 2 * m, dst, lent)
    kept.give(made)


def _rectangle_lent(operation: Int, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises -> FnResult:
    """`_rectangle` where the bounds (or the other rectangle) of at least one coordinate lie on the device: the same numbers
    made there (spatial/box_lent.mojo), and every answer stays there."""
    var xt = _array(a, q, 0)
    var xl = _array(a, q, 1)
    var m = _box_size(xt, xl)
    var top_there = on_device(xt.dtype)
    var low_there = on_device(xl.dtype)
    var kept = LentAnswers(True)
    if operation == PT_RECTANGLE:
        var made = FnResult([String("maxes"), String("mins"), String("bounds")], [FN_F64, FN_F64, FN_F64])
        var maxes = kept.alloc(made, 0, [m])
        var mins = kept.alloc(made, 1, [m])
        var bounds = kept.alloc(made, 2, [2, m])
        box_answers(box_lent(xt.address, top_there, xl.address, low_there, m, BOX_BOUNDS), m, maxes, mins, bounds)
        kept.give(made)
        return made^
    var box = box_lent(xt.address, top_there, xl.address, low_there, m, BOX_WORDS)
    var none = List[Int]()
    if operation == PT_RECT_VOLUME:
        var made = _one(String("volume"))
        box_volume(box, m, kept.alloc(made, 0, none))
        kept.give(made)
        return made^
    if operation == PT_RECT_SPLIT:
        var axis = _split_axis(q[unsafe_offset=40], m)
        var made = _split_result()
        var dst = List[Int](capacity=4)
        for k in range(4):  # small-loop(the four answers)
            dst.append(kept.alloc(made, k, [m]))
        box_split(box, m, axis, dw(f[unsafe_offset=0]), dst)
        kept.give(made)
        return made^
    var p = f[unsafe_offset=0]
    _p_admit(p)
    var made = _one(String("distance"))
    if operation == PT_RECT_NEAR_POINT or operation == PT_RECT_FAR_POINT:
        _box_points(operation, a, q, p, m, Int(box.unsafe_ptr()), True, made)
        _ = box^  # (read through its address until here)
        return made^
    var x = _array(a, q, 2)
    var theirs = _other_size(x)
    _boxes_broadcast(m, theirs)
    var lows = x.address + 8 * theirs  # (its mins are the second row)
    var other = box_lent(x.address, on_device(x.dtype), lows, on_device(x.dtype), theirs, BOX_WORDS)
    var gap = box_gap(box, m, other, theirs, operation == PT_RECT_NEAR_RECT)
    var dst = kept.alloc(made, 0, none)
    _gap_norm(p, max(m, theirs), Int(gap.unsafe_ptr()), dst, POINTS_Y_LENT | POINTS_ANSWER_STAYS)
    _ = gap^  # (read through their addresses until here)
    _ = other^
    _ = box^
    kept.give(made)
    return made^


# ---------------------------------------------------------------- geometric_slerp


def _slerp(a: FnIntPtr, q: FnIntPtr, tol_in: Float64) raises -> FnResult:
    var xs = _array(a, q, 0)
    var xe = _array(a, q, 1)
    var xt = _array(a, q, 2)
    if xt.rank() > 1:
        raise Error("ValueError: The interpolation parameter value must be one dimensional.")
    if xs.rank() != 1 or xe.rank() != 1:
        raise Error("ValueError: Start and end coordinates must be one-dimensional")
    if xs.count() != xe.count():
        raise Error("ValueError: The dimensions of start and end must match (have same size)")
    var d = xs.count()
    if d < 2:
        raise Error("ValueError: The start and end coordinates must both be in at least two-dimensional space")
    var asked = xt.count()
    # the points of the arc are spatial/points_cells.mojo's item, a thread a point on a GPU column (lane w807), and so are
    # its two directions, its angle and the size of the second: one item over the ends' coordinates, where the ends lie
    var arc = ArcEnds(d, dw(abs(tol_in)), xs.address, on_device(xs.dtype), xe.address, on_device(xe.dtype))
    if arc.marks == ARC_OFF:
        raise Error("ValueError: start and end are not on a unit n-sphere")
    var made = _one(String("path"))
    if arc.marks == ARC_ANTIPODES:
        made.notice(1, String("start and end are antipodes using the specified tolerance; this may cause ambiguous slerp paths"))
    var shape = List[Int]()
    if xt.rank() != 0:
        shape.append(asked)
    shape.append(d)
    var kept = LentAnswers((on_device(xt.dtype) or on_device(xs.dtype) or on_device(xe.dtype)) and asked > 0)
    var dst = kept.alloc(made, 0, shape)
    slerp_fold(asked, arc, xt.address, on_device(xt.dtype), dst, kept.there)
    kept.give(made)
    return made^


# ---------------------------------------------------------------- directed_hausdorff


def _hausdorff(a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """The point of u farthest from its nearest point of v; on a tie the lowest rows."""
    var xu = _array(a, q, 0)
    var xv = _array(a, q, 1)
    if xu.rank() != 2 or xv.rank() != 2:
        raise Error("ValueError: mojolearn.spatial.distance.directed_hausdorff: u and v must be 2-D, got shapes "
                    + fn_shape_text(xu.dims) + " and " + fn_shape_text(xv.dims))
    var d = xu.dims[1]
    if xv.dims[1] != d:
        raise Error("ValueError: u and v need to have the same number of columns")
    var n = xu.dims[0]
    var m = xv.dims[0]
    if n == 0 or m == 0:
        raise Error("ValueError: mojolearn.spatial.distance.directed_hausdorff: u and v must each hold a point")
    _few_enough(n * d, m * d)
    # lane w807: each row's nearest row, the farthest of a block and of the blocks are spatial/points_cells.mojo's steps
    # on this library's column (they stood here as a host loop for every library, the last of them over one core)
    var rows = List[Int32]()
    var square = hausdorff_fold(n, m, d, xu.address, xv.address, _lent_pair(xu, xv), rows)
    var made = FnResult([String("d")], [FN_F64])
    var value: List[Float64] = [sqrt(dv(square))]
    var none = List[Int]()
    _put(made, 0, value, none)
    made.fields.append(field_i64(String("index_1"), Int(rows[0])))
    made.fields.append(field_i64(String("index_2"), Int(rows[1])))
    return made^


# ---------------------------------------------------------------- the checks of a distance matrix


def _matrix_fault(x: FnArray, tol: Float64, name: String) raises -> String:
    """The first condition of SciPy's is_valid_dm that D breaks, in its words ("": none)."""
    var what = "Distance matrix " + name + "must "
    if x.rank() != 2:
        return what + "have shape=2 (i.e. be two-dimensional)."
    var n = x.dims[0]
    if x.dims[1] != n:
        return what + "be square, got shape " + fn_shape_text(x.dims) + "."
    var marks = matrix_marks(x.address, on_device(x.dtype), n, tol)
    var words = String(".") if tol == 0.0 else " within tolerance " + _five_places(tol) + "."
    if marks[MARK_UNEVEN] != 0:
        return what + "be symmetric" + words
    if marks[MARK_DIAGONAL] != 0:
        return ("Distance matrix " + name + "diagonal must be " + ("zero" if tol == 0.0 else "close to zero") + words)
    return String("")


def _five_places(v: Float64) -> String:
    """SciPy's `{tol:5.5f}` of its messages."""
    if not (abs(v) < 1e12):  # infinite, a NaN, or past what five more digits of an Int hold
        return String(v)
    var scaled = Int(abs(v) * 100000.0 + 0.5)  # (to the nearest: v is not negative here)
    var rest = String(scaled % 100000)
    var zeros = String("")
    for _ in range(5 - rest.byte_length()):  # small-loop(at most four)
        zeros += "0"
    return ("-" if v < 0.0 else "") + String(scaled // 100000) + "." + zeros + rest


def _condensed_fault(x: FnArray, name: String, mut n: Int) -> String:
    """SciPy's is_valid_y; n is the number of observations."""
    if x.rank() != 1:
        return "Condensed distance matrix " + name + "must have shape=1 (i.e. be one-dimensional)."
    var count = x.dims[0]
    n = 0
    while n * (n - 1) // 2 < count:  # small-loop(at most sqrt(2 count) steps, no array read)
        n += 1
    if n * (n - 1) // 2 != count:
        return ("Length n of condensed distance matrix " + name + "must be a binomial coefficient, i.e. there must be a k "
                + "such that (k \\choose 2)=n)!")
    return String("")


def _check(operation: Int, a: FnIntPtr, q: FnIntPtr, tol: Float64) raises -> FnResult:
    var x = _array(a, q, 0)
    var matrix = operation == PT_VALID_DM or operation == PT_NUM_OBS_DM
    var counts = operation == PT_NUM_OBS_DM or operation == PT_NUM_OBS_Y
    var given = (String("d") if matrix else String("Y")) if counts else fn_text(a[unsafe_offset=3], q[unsafe_offset=42])
    var name = "'" + given + "' " if given.byte_length() > 0 else String("")
    var n = 0
    var fault: String
    if matrix:
        fault = _matrix_fault(x, Float64(_nd_inf()) if counts else tol, name)
        n = x.dims[0] if x.rank() > 0 else 0
    else:
        fault = _condensed_fault(x, name, n)
        if operation == PT_NUM_OBS_Y and fault.byte_length() == 0 and x.dims[0] == 0:
            raise Error("ValueError: The number of observations cannot be determined on an empty distance matrix.")
    var made = FnResult(List[String](), List[Int]())
    if counts:
        if fault.byte_length() > 0:
            raise Error("ValueError: " + fault)
        made.fields.append(field_i64(String("n"), n))
        return made^
    var valid = fault.byte_length() == 0
    if not valid and q[unsafe_offset=40] != 0:
        raise Error("ValueError: " + fault)
    made.fields.append(ResultArray(String("valid"), FN_U8, 0, 1, 0, List[UInt8](length=1, fill=UInt8(1) if valid
                                                                                 else UInt8(0))))
    if not valid and q[unsafe_offset=41] != 0:
        made.notice(1, fault^)
    return made^


# ---------------------------------------------------------------- the entry


def _run(operation: Int, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises -> FnResult:
    if operation <= PT_MINKOWSKI:
        return _minkowski(a, q, f[unsafe_offset=0], operation == PT_MINKOWSKI)
    if operation >= PT_RECTANGLE:
        # (43 .. 45: the dtype words of the maxes, the mins and, of a distance to another rectangle, its bounds)
        var there = on_device(q[unsafe_offset=43] | q[unsafe_offset=44]) or (
            operation >= PT_RECT_NEAR_RECT and on_device(q[unsafe_offset=45]))
        if there and _array(a, q, 0).count() > 0 and (operation < PT_RECT_NEAR_RECT or _array(a, q, 2).count() > 0):
            return _rectangle_lent(operation, a, q, f)
        return _rectangle(operation, a, q, f)
    if operation == PT_SLERP:
        return _slerp(a, q, f[unsafe_offset=0])
    if operation == PT_HAUSDORFF:
        return _hausdorff(a, q)
    return _check(operation, a, q, f[unsafe_offset=0])


def spatial_points_fn_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int, context: Int,
                         sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.spatial.points.v1" (module note)."""
    try:
        if (na != POINTS_FN_ADDRESSES or np != POINTS_FN_INTS or nf != POINTS_FN_FLOATS or not aa or not pp or not ff
                or not result):
            raise Error("RuntimeError: mojolearn.spatial points entry: the request layout differs")
        if operation < 0 or operation >= POINTS_FN_OPERATION_COUNT:
            raise Error("RuntimeError: mojolearn.spatial points entry: unknown operation " + String(operation))
        var wide = LentWide(aa, na, pp, np)  # (float32 or int32 numbers on the device widened there)
        for k in range(3):  # small-loop(the request's arrays)
            wide.ranked(k, 43 + k, 9 * k)
        var made = _run(operation, FnIntPtr(unsafe_from_address=wide.aa), FnIntPtr(unsafe_from_address=wide.pp),
                        FnF64Ptr(unsafe_from_address=ff))
        wide.keep()
        FnIntPtr(unsafe_from_address=result)[] = made.mint()
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
