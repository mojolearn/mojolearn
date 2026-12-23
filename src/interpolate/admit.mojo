# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE REQUEST OF THE INTERPOLATION FUNCTIONS AND ITS CHECKS (lane w764), shared by the entries of interpolate/*_entry.mojo.

THE REQUEST ("mojolearn.interpolate.functions.v1", core/schema/functions/interpolate_functions.json):
  addresses 0 .. 6   the arrays, float64 (a row's "arrays" name them in order; 0: absent or empty); 7 the grid's list
  ints 9 k           array k's rank, 9 k + 1 .. 9 k + 8 its extents
  ints 64 .. 79      the function's own words (each function names them)
  floats 0 .. 3      its numbers

ON THE HOST, on every column: these checks (one pass over the places of the data, one over the points asked for where a
point outside is an error), and the coordinates a neighbour search takes, which a GPU library reports
(interpolate/field_entry.mojo). Everything after, the sort of places given out of order too, runs where the call was asked
to (interpolate/run.mojo).

UNSAFE OPERATIONS. The caller's arrays and the answers' fields are addresses (core/fn_entry_kit.mojo: the request's and
the results' own form), and a host task takes the address of what it reads or writes; each owner is named after its tasks.
Everything between is lists and the run's own words."""
from core.fn_entry_kit import FN_F64, FnF64Ptr, FnIntPtr, FnResult, fn_numbers
from core.host_finite_scan import host_all_finite_f64
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work

comptime INTERPOLATE_FN_ABI = "mojolearn.interpolate.functions.v1"
comptime INTERPOLATE_FN_ADDRESSES = 8
comptime INTERPOLATE_FN_INTS = 80
comptime INTERPOLATE_FN_FLOATS = 4
#: the function's first own int
comptime IP_P = 64
#: the address of the grid's list
comptime IP_LIST = 7

comptime _INF = Float64(1.7976931348623157e308)  # above it: infinite


struct InterpArray(Copyable, Movable):
    """One array of the call: where its numbers are (0: none, or an empty one) and its extents."""
    var address: Int
    var dims: List[Int]
    var given: Bool

    def __init__(out self):
        """No array."""
        self.address = 0
        self.dims = List[Int]()
        self.given = False

    def __init__(out self, a: FnIntPtr, q: FnIntPtr, k: Int):
        self.address = a[k]
        self.dims = List[Int]()
        for d in range(q[9 * k]):  # small-loop(the axes: at most 8)
            self.dims.append(q[9 * k + 1 + d])
        self.given = a[k] != 0 or len(self.dims) > 0

    def count(self) -> Int:
        return ip_product(self.dims, 0, len(self.dims))

    def numbers(self) -> List[Float64]:
        """Its numbers, copied once: the places of the data, which the checks and the plan of a fit read."""
        return fn_numbers(self.address, self.count())


def ip_product(dims: List[Int], first: Int, end: Int) -> Int:
    var n = 1
    for k in range(first, end):  # small-loop(the axes: at most 8)
        n *= dims[k]
    return n


def ip_needed(array: InterpArray, where: String, name: String) raises:
    if not array.given:
        raise Error("TypeError: " + where + ": " + name + " is required")


def ip_line(array: InterpArray, where: String, name: String) raises -> List[Float64]:
    """The numbers of a 1-D array."""
    ip_needed(array, where, name)
    if len(array.dims) != 1:
        raise Error("ValueError: " + where + ": " + name + " must be 1-dimensional")
    return array.numbers()


struct Middle(ImplicitlyCopyable, Movable):
    """An array of values (before, n, after): the extents before the interpolation axis, along it and after it."""
    var axis: Int
    var before: Int
    var n: Int
    var after: Int

    def __init__(out self, dims: List[Int], axis: Int, where: String) raises:
        var rank = len(dims)
        if rank == 0:
            raise Error("ValueError: " + where + ": the values must have at least one dimension")
        if axis < -rank or axis >= rank:
            raise Error("ValueError: axis " + String(axis) + " is out of bounds for array of dimension " + String(rank))
        self.axis = axis + rank if axis < 0 else axis
        self.before = ip_product(dims, 0, self.axis)
        self.n = dims[self.axis]
        self.after = ip_product(dims, self.axis + 1, rank)

    def curves(self) -> Int:
        return self.before * self.after


def ip_replaced(dims: List[Int], axis: Int, points: List[Int]) -> List[Int]:
    """dims with `points` in the place of the axis."""
    var made = List[Int]()
    for k in range(axis):  # small-loop(the axes)
        made.append(dims[k])
    for k in range(len(points)):  # small-loop(the axes)
        made.append(points[k])
    for k in range(axis + 1, len(dims)):  # small-loop(the axes)
        made.append(dims[k])
    return made^


def ip_shape(first: List[Int], dims: List[Int], skipped: Int) -> List[Int]:
    """`first`, then dims without its axes before `skipped`."""
    var made = first.copy()
    for k in range(skipped, len(dims)):  # small-loop(the axes)
        made.append(dims[k])
    return made^


def ip_axis_shape(points: List[Int], dims: List[Int], skipped: Int, axis_word: Int, mut before: Int) raises -> List[Int]:
    """The answer's extents where the points' axes stand after `axis_word` of the values' axes, dims from `skipped` on;
    `before` becomes the product of those. A negative one counts from the end of the data's axes, one more than those left.
    scipy's refusal of an axis there is not."""
    var most = len(dims) - skipped
    var axis = axis_word + most + 1 if axis_word < 0 else axis_word
    if axis < 0 or axis > most:
        raise Error("ValueError: axis=" + String(axis_word) + " must be between 0 and " + String(most))
    before = ip_product(dims, skipped, skipped + axis)
    var made = List[Int]()
    for k in range(skipped, skipped + axis):  # small-loop(the axes)
        made.append(dims[k])
    made.extend(points.copy())
    return ip_shape(made, dims, skipped + axis)


def ip_axes_first(dims: List[Int], axis: Int, count: Int) -> List[Int]:
    """The extents once the `count` axes from `axis` on have moved to the front."""
    var made = List[Int]()
    for k in range(count):  # small-loop(the axes)
        made.append(dims[axis + k])
    for k in range(len(dims)):  # small-loop(the axes)
        if k < axis or k >= axis + count:
            made.append(dims[k])
    return made^


comptime ORDER_RISES = 0    # each place above the one before it
comptime ORDER_REPEATS = 1  # none below the one before it
comptime ORDER_FALLS = 2
comptime ORDER_BROKEN = 3   # a NaN or an infinity


def ip_order(x: List[Float64]) -> Int:
    """How the places stand (ORDER_*): one pass over them, once a call."""
    var state = ORDER_RISES
    for i in range(len(x)):  # admission: the places of the data
        if not (abs(x[i]) <= _INF):
            return ORDER_BROKEN
        if i > 0 and not (x[i] > x[i - 1]):
            state = max(state, ORDER_REPEATS if x[i] == x[i - 1] else ORDER_FALLS)
    return state


def ip_finite(array: InterpArray, text: String) raises:
    if array.count() > 0 and not host_all_finite_f64(FnF64Ptr(unsafe_from_address=array.address), array.count()):
        raise Error(text)


def ip_outside_at(address: Int, count: Int, low: Float64, high: Float64, step: Int = 1) -> Int:
    """The first of `count` points, `step` numbers apart, that is below `low` or above `high` (a NaN is neither); -1 where
    there is none. One split over the cores."""
    if count <= 0:
        return -1
    var tasks = max(host_predict_task_count_work(count, 2 * count), 1)
    var chunk = host_predict_chunk(count, tasks)
    var found = List[Int](length=tasks, fill=-1)
    var found_at = Int(found.unsafe_ptr())

    def part(t: Int) {imm address, imm count, imm low, imm high, imm step, imm chunk, imm found_at}:
        var x = FnF64Ptr(unsafe_from_address=address)
        for i in range(t * chunk, min((t + 1) * chunk, count)):  # parallel: this task's points
            if x[i * step] < low or x[i * step] > high:
                FnIntPtr(unsafe_from_address=found_at)[t] = i
                return

    host_parallelize(part, tasks, 2 * count)
    for t in range(tasks):  # small-loop(one word a task)
        if found[t] >= 0:
            return found[t]
    return -1


def ip_ranges(address: Int, n: Int, d: Int, mut low: List[Float64], mut high: List[Float64]):
    """The least and the greatest of each coordinate of n >= 1 points of d finite numbers. One task a coordinate."""
    low = List[Float64](length=d, fill=0.0)
    high = List[Float64](length=d, fill=0.0)
    var low_at = Int(low.unsafe_ptr())
    var high_at = Int(high.unsafe_ptr())

    def coordinate(e: Int) {imm address, imm low_at, imm high_at, imm n, imm d}:
        var p = FnF64Ptr(unsafe_from_address=address)
        var least = p[e]
        var most = p[e]
        for i in range(1, n):  # parallel: this task's coordinate
            least = min(least, p[i * d + e])
            most = max(most, p[i * d + e])
        FnF64Ptr(unsafe_from_address=low_at)[e] = least
        FnF64Ptr(unsafe_from_address=high_at)[e] = most

    host_parallelize(coordinate, d, 2 * n * d)


def ip_asked_shape(asked: InterpArray, d: Int, mut shape: List[Int]) raises -> Int:
    """How many points of d coordinates (..., d) holds, `shape` its extents before the last; a 1-D array is one point of d
    numbers, or with d 1 as many points on a line."""
    var rank = len(asked.dims)
    var total = asked.count()
    if d == 1 and (rank <= 1 or asked.dims[rank - 1] != 1):
        shape = asked.dims.copy()
        return total
    if rank == 0 or asked.dims[rank - 1] != d:
        raise Error("ValueError: number of dimensions in xi does not match x")
    shape = List[Int]()
    for e in range(rank - 1):  # small-loop(the axes)
        shape.append(asked.dims[e])
    return total // d


def ip_rows_within(address: Int, count: Int, low: Int, high: Int) -> Bool:
    """Whether every one of `count` int64 numbers lies in low .. high - 1. One split over the cores."""
    if count <= 0:
        return True
    var tasks = max(host_predict_task_count_work(count, count), 1)
    var chunk = host_predict_chunk(count, tasks)
    var found = List[Int](length=tasks, fill=0)
    var found_at = Int(found.unsafe_ptr())

    def part(t: Int) {imm address, imm count, imm low, imm high, imm chunk, imm found_at}:
        var x = FnIntPtr(unsafe_from_address=address)
        for i in range(t * chunk, min((t + 1) * chunk, count)):  # parallel: this task's numbers
            if x[i] < low or x[i] >= high:
                FnIntPtr(unsafe_from_address=found_at)[t] = 1
                return

    host_parallelize(part, tasks, count)
    for t in range(tasks):  # small-loop(one word a task)
        if found[t] != 0:
            return False
    return True


def ip_not_nan(value: Float64, where: String, name: String) raises -> Float64:
    if value != value:
        raise Error("ValueError: " + where + ": " + name + " must be a number, got NaN")
    return value


def ip_fields(var names: List[String]) -> FnResult:
    """A result of float64 fields of these names."""
    var dtypes = List[Int](length=len(names), fill=FN_F64)
    return FnResult(names^, dtypes^)


def ip_field(name: String) -> FnResult:
    var names: List[String] = [name.copy()]
    return ip_fields(names^)


def ip_write(mut fields: FnResult, which: Int, values: List[Float64], shape: List[Int]) raises:
    """Field `which`: these numbers (the places of the data, or a small table)."""
    var dst = FnF64Ptr(unsafe_from_address=fields.alloc(which, shape))
    for k in range(len(values)):  # PACK: the places, or a small table
        dst[k] = values[k]


def ip_one(n: Int) -> List[Int]:
    """The shape (n,)."""
    return List[Int](length=1, fill=n)
