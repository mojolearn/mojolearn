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
  addresses 0 .. 2 the arrays (float64), 3 the name; ints 9 k array k's rank, 9 k + 1 .. 9 k + 8 its extents

WHERE. Host float64 on every column, the rows split over the cores; every product that is added is pinned, so the bits are the
same everywhere. A GPU library says so of the pass over the data (core/host_ran.mojo). CARE: once per call; nothing is
allocated in a loop. No state."""
from std.math import sqrt
from checks.numerics import _nd_inf, identical_mul64, identical_pow64
from core.atan_d64 import datan2_words
from core.d64_words import dv, dw
from core.fn_entry_kit import (
    FN_F64, FN_U8, FnArray, FnF64Ptr, FnIntPtr, FnResult, field_i64, fn_array, fn_numbers, fn_shape_text, fn_text,
)
from core.host_parallel import host_parallelize
from core.host_ran import HOST_RAN_REPORTS, host_ran_text
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.result_store import ResultArray
from core.special_elem_d64 import sx_sincos
from spatial.matrix_check import MARK_DIAGONAL, MARK_UNEVEN, matrix_marks

comptime POINTS_FN_ABI = "mojolearn.spatial.points.v1"
comptime POINTS_FN_OPERATION_COUNT = 8
comptime POINTS_FN_OPERATIONS = "0 minkowski_distance_p -;1 minkowski_distance -;2 geometric_slerp -;3 directed_hausdorff -;4 is_valid_dm -;5 is_valid_y -;6 num_obs_dm -;7 num_obs_y -"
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
#: the distances of one host task
comptime _CHUNK = 1024


def _array(a: FnIntPtr, q: FnIntPtr, k: Int) raises -> FnArray:
    return fn_array(a, q, k, 9 * k, -1)


def _put(mut made: FnResult, which: Int, values: List[Float64], shape: List[Int]) raises:
    var dst = FnF64Ptr(unsafe_from_address=made.alloc(which, shape))
    for i in range(len(values)):  # small-loop(one answer's words, once per call)
        dst[i] = values[i]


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
    var sx = _steps(x.dims, rank)
    var sy = _steps(y.dims, rank)
    var d = shape.pop()
    var count = 1
    for k in range(rank - 1):  # small-loop(at most 7 axes)
        count *= shape[k]
    var xs = fn_numbers(x.address, x.count())
    var ys = fn_numbers(y.address, y.count())
    var found = List[Float64](length=count, fill=0.0)
    var inf = Float64(_nd_inf())

    def part(t: Int) {mut found, imm xs, imm ys, imm sx, imm sy, imm shape, imm rank, imm d, imm count, imm p, imm root, imm inf}:
        for i in range(t * _CHUNK, min((t + 1) * _CHUNK, count)):  # parallel: this task's distances
            var left = i
            var atx = 0
            var aty = 0
            for k in range(rank - 2, -1, -1):  # small-loop(at most 7 axes)
                var at = left % shape[k]
                left //= shape[k]
                atx += at * sx[k]
                aty += at * sy[k]
            var total = 0.0
            for k in range(d):  # the coordinates, in order
                var gap = abs(ys[aty + k * sy[rank - 1]] - xs[atx + k * sx[rank - 1]])
                if p == inf:
                    total = gap if gap > total or gap != gap else total
                elif p == 1.0:
                    total += gap
                elif p == 2.0:
                    total += identical_mul64(gap, gap)
                else:
                    total += identical_pow64(gap, p)
            if root and p != inf and p != 1.0:
                total = sqrt(total) if p == 2.0 else identical_pow64(total, 1.0 / p)
            found[i] = total

    host_parallelize(part, (count + _CHUNK - 1) // _CHUNK, count * max(d, 1) * 4)
    var made = _one(String("distance"))
    _put(made, 0, found, shape)
    return made^


# ---------------------------------------------------------------- geometric_slerp


def _dot(u: List[Float64], v: List[Float64]) -> Float64:
    var total = 0.0
    for k in range(len(u)):  # small-loop(one point's coordinates)
        total += identical_mul64(u[k], v[k])
    return total


def _less(v: List[Float64], q: List[Float64]) -> List[Float64]:
    """v without its part along the unit vector q, taken away twice."""
    var w = v.copy()
    for _ in range(2):
        var along = _dot(w, q)
        for k in range(len(w)):  # small-loop(one point's coordinates)
            w[k] -= identical_mul64(along, q[k])
    return w^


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
    var start = fn_numbers(xs.address, d)
    var end = fn_numbers(xe.address, d)
    var t = fn_numbers(xt.address, xt.count())
    var same = True
    for k in range(d):  # small-loop(one point's coordinates)
        same = same and start[k] == end[k]
    var n1 = sqrt(_dot(start, start))
    var n2 = sqrt(_dot(end, end))
    if not same and not (abs(n1 - 1.0) <= 1e-9 and abs(n2 - 1.0) <= 1e-9):
        raise Error("ValueError: start and end are not on a unit n-sphere")
    var made = _one(String("path"))
    var path = List[Float64](capacity=len(t) * d)
    if same:
        for _ in range(len(t)):  # small-loop(the points asked for)
            path.extend(start.copy())
    else:
        var gap = 0.0
        for k in range(d):  # small-loop(one point's coordinates)
            gap += identical_mul64(start[k] - end[k], start[k] - end[k])
        if abs(sqrt(gap) - 2.0) <= abs(tol_in):
            made.notice(1, String("start and end are antipodes using the specified tolerance; this may cause ambiguous slerp paths"))
        var first = start.copy()
        for k in range(d):  # small-loop(one point's coordinates)
            first[k] = first[k] / n1
        var across = _less(end, first)
        var size = sqrt(_dot(across, across))
        # the angle from the end's parts along the start and across it
        var angle = datan2_words(dw(identical_mul64(n1, size)), dw(_dot(start, end)))
        if size == 0.0:
            # opposite points: the path goes by the axis on which the start is smallest
            var axis = 0
            for k in range(d):  # small-loop(one point's coordinates)
                if abs(first[k]) < abs(first[axis]):
                    axis = k
            across = List[Float64](length=d, fill=0.0)
            across[axis] = 1.0
            across = _less(across, first)
            size = sqrt(_dot(across, across))
        for i in range(len(t)):  # small-loop(the points asked for)
            var sc = sx_sincos(dw(identical_mul64(t[i], dv(angle))))
            var s = dv(sc[0]) / size
            var c = dv(sc[1])
            for k in range(d):
                path.append(identical_mul64(first[k], c) + identical_mul64(across[k], s))
    if xt.rank() == 0:
        _put(made, 0, path, [d])
    else:
        _put(made, 0, path, [len(t), d])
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
    var u = fn_numbers(xu.address, n * d)
    var v = fn_numbers(xv.address, m * d)
    var nearest = List[Float64](length=n, fill=0.0)
    var which = List[Int](length=n, fill=0)

    def part(i: Int) {mut nearest, mut which, imm u, imm v, imm m, imm d}:
        var least = 0.0
        var at = 0
        for j in range(m):  # the points of v
            var total = 0.0
            for k in range(d):
                var gap = u[i * d + k] - v[j * d + k]
                total += identical_mul64(gap, gap)
            if j == 0 or total < least:
                least = total
                at = j
        nearest[i] = least
        which[i] = at

    host_parallelize(part, n, n * m * d)
    var far = 0
    for i in range(1, n):  # small-loop(one compare per point of u, once per call)
        if nearest[i] > nearest[far]:
            far = i
    var made = FnResult([String("d")], [FN_F64])
    _put(made, 0, [sqrt(nearest[far])], List[Int]())
    made.fields.append(field_i64(String("index_1"), far))
    made.fields.append(field_i64(String("index_2"), which[far]))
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
    var marks = matrix_marks(fn_numbers(x.address, n * n), n, tol)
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
    var scaled = Int(round(abs(v) * 100000.0))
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
    var given = (String("d") if matrix else String("Y")) if counts else fn_text(a[3], q[42])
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
    if not valid and q[40] != 0:
        raise Error("ValueError: " + fault)
    made.fields.append(ResultArray(String("valid"), FN_U8, 0, 1, 0, List[UInt8](length=1, fill=UInt8(1) if valid
                                                                                 else UInt8(0))))
    if not valid and q[41] != 0:
        made.notice(1, fault^)
    return made^


# ---------------------------------------------------------------- the entry


def _run(operation: Int, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises -> FnResult:
    if operation <= PT_MINKOWSKI:
        var made = _minkowski(a, q, f[0], operation == PT_MINKOWSKI)
        _on_host(made, String("spatial.minkowski_distance") if operation == PT_MINKOWSKI
                 else String("spatial.minkowski_distance_p"))
        return made^
    if operation == PT_SLERP:
        return _slerp(a, q, f[0])
    if operation == PT_HAUSDORFF:
        var made = _hausdorff(a, q)
        _on_host(made, String("spatial.distance.directed_hausdorff"))
        return made^
    return _check(operation, a, q, f[0])


def _on_host(mut made: FnResult, name: String):
    comptime if HOST_RAN_REPORTS:
        made.notice(1, host_ran_text(name, String("the pass over the points"), String("it is computed in float64")))


def spatial_points_fn_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int, context: Int,
                         sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.spatial.points.v1" (module note)."""
    try:
        if (na != POINTS_FN_ADDRESSES or np != POINTS_FN_INTS or nf != POINTS_FN_FLOATS or not aa or not pp or not ff
                or not result):
            raise Error("RuntimeError: mojolearn.spatial points entry: the request layout differs")
        if operation < 0 or operation >= POINTS_FN_OPERATION_COUNT:
            raise Error("RuntimeError: mojolearn.spatial points entry: unknown operation " + String(operation))
        var made = _run(operation, FnIntPtr(unsafe_from_address=aa), FnIntPtr(unsafe_from_address=pp),
                        FnF64Ptr(unsafe_from_address=ff))
        FnIntPtr(unsafe_from_address=result)[] = made.mint()
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
