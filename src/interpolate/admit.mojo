# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE REQUEST OF THE INTERPOLATION FUNCTIONS AND ITS CHECKS (lane w764), shared by the entries of interpolate/*_entry.mojo.

THE REQUEST ("mojolearn.interpolate.functions.v1", core/schema/functions/interpolate_functions.json):
  addresses 0 .. 6   the arrays, float64 (a row's "arrays" name them in order; 0: absent or empty); 7 the grid's list
  ints 9 k           array k's rank, 9 k + 1 .. 9 k + 8 its extents
  ints 64 .. 79      the function's own words (each function names them)
  ints 80 + k        array k's dtype word (float64; core/device_write.mojo DEVICE_ARRAY_BIT where it is lent on the device; a
                     list's arrays carry theirs in the list's table)
  floats 0 .. 7      its numbers

ON THE HOST, on every column: these checks (one pass over the places of the data, one over the points asked for where a
point outside is an error), and the coordinates a neighbour search takes, which a GPU library reports
(interpolate/field_entry.mojo). Everything after, the sort of places given out of order too, runs where the call was asked
to (interpolate/run.mojo).

UNSAFE OPERATIONS. The caller's arrays and the answers' fields are addresses (core/fn_entry_kit.mojo: the request's and
the results' own form): `InterpArray` makes the typed pointer of an array, and the checks take that. What a check's tasks
write is a list they borrow. Everything between is lists and the run's own words."""
from core.device_lent import LENT_INFINITE, LENT_NAN, LentAnswers, lent_home, lent_marks
from core.device_write import DEVICE_ARRAY_BIT, on_device
from core.fn_array_list import fn_array_list
from core.fn_entry_kit import FN_C128, FN_F64, FnArray, FnF64Ptr, FnIntPtr, FnResult, fn_numbers, fn_shape_text
from core.host_finite_scan import host_all_finite_f64
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from core.host_ran import HOST_RAN_REPORTS
from core.hostptr import f64_ptr
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.neural_context import process_ctx
from core.result_array import result_ran_on_cpu
from core.structured_context import STRUCTURED_CTX_SLOT
from interpolate.lent_checks import lent_outside, lent_rows_outside
from interpolate.run import InterpRun
from interpolate.words import IC_AXIS, IC_RANGE_PART, IC_STACK, IC_TAKE, InterpArgs, RANGE_BLOCK

comptime INTERPOLATE_FN_ABI = "mojolearn.interpolate.functions.v1"
comptime INTERPOLATE_FN_ADDRESSES = 8
comptime INTERPOLATE_FN_INTS = 87
#: array k's dtype word (lane w891; k 0 .. 6)
comptime IP_DTYPES = 80
comptime INTERPOLATE_FN_FLOATS = 8
#: the function's first own int
comptime IP_P = 64
#: the address of the grid's list
comptime IP_LIST = 7

comptime _INF = Float64(1.7976931348623157e308)  # above it: infinite


# ---------------------------------------------------------------- complex values
# Every function here that takes complex values is linear in them with real weights, so they are twice as many real curves: an
# axis more, the last, that holds the two parts (lane w992). `ip_pairs_axis` writes it into the request's extents before the
# function reads them; the function's own words do not know of it but where its answer is made (`ip_alloc`) and where a
# point outside takes a number (`ip_outside_words`, `ip_outside_given`).


@always_inline
def ip_is_pairs(q: FnIntPtr, k: Int) -> Bool:
    """Whether array k of the request is complex128."""
    return (q[unsafe_offset=IP_DTYPES + k] & ~DEVICE_ARRAY_BIT) == FN_C128


def ip_value_arrays(operation: Int, mut axis_word: Int, mut lowest: Int, mut highest: Int) -> List[Int]:
    """The arrays of values of an operation that takes complex ones (interpolate/fn_entry.mojo INTERPOLATE_FN_OPERATIONS; the
    first is always given), none of another. axis_word: its own int that counts the first one's axes, or -1; from lowest - rank
    to highest + rank are the ones that name a place."""
    axis_word = -1
    lowest = 0
    highest = -1
    if operation == 0:  # interp1d_values: y
        axis_word = 2
        return [1]
    if operation == 2:  # cubic_spline: y and the derivatives at the ends
        axis_word = 0
        return [1, 2, 3]
    if operation == 8 or operation == 9 or operation == 10 or operation == 35:  # the pieces' c; interpn's values
        return [0]
    if operation == 14 or operation == 17 or operation == 18 or operation == 19:  # a spline's c
        return [1]
    if operation == 15:  # bspline: c, whose axes after the first the points' may stand among
        axis_word = 3
        return [1]
    if operation == 24:  # make_interp_spline: y and the derivatives at the ends
        axis_word = 1
        return [1, 4, 6]
    if operation == 25 or operation == 43:  # make_lsq_spline: y; spline_coefficients: c
        axis_word = 1
        return [1]
    if operation == 42:  # piece_coefficients: c, whose two axes stand from this one on
        axis_word = 0
        lowest = 2
        highest = -2
        return [0]
    return List[Int]()


def _as_pairs(real: InterpArray) -> List[Float64]:
    """Real numbers as complex ones: each with the second part 0. One split over the cores."""
    var count = real.count()
    var words = List[Float64](length=2 * count, fill=0.0)
    var src = real.f64()
    var tasks = max(host_predict_task_count_work(count, 2 * count), 1)
    var chunk = host_predict_chunk(count, tasks)

    def part(t: Int) {mut words, imm src, imm count, imm chunk}:
        for i in range(t * chunk, min((t + 1) * chunk, count)):  # parallel: this task's numbers
            words[2 * i] = src[unsafe_offset=i]

    host_parallelize(part, tasks, 2 * count)
    return words^


def ip_pairs_axis(operation: Int, a: FnIntPtr, mut q: List[Int], mut addresses: List[Int],
                  mut held: List[List[Float64]]) raises:
    """The request of an operation given complex values, with their two parts as one axis more; every other request as it is.
    Once a call: a look at the values' dtypes. Values and derivatives at their ends of which one is complex are all complex,
    as scipy's: the real ones are copied to pairs in `held`, and `addresses` is then the request's addresses with theirs
    (else it stays empty); the caller names both after the call."""
    var axis_word = -1
    var lowest = 0
    var highest = -1
    var arrays = ip_value_arrays(operation, axis_word, lowest, highest)
    if len(arrays) == 0:
        return
    var complex = False
    for j in range(len(arrays)):  # small-loop(one to three arrays)
        var k = arrays[j]
        if (q[IP_DTYPES + k] & ~DEVICE_ARRAY_BIT) == FN_C128:  # (0 where the array was not given)
            complex = True
    if not complex:
        return
    for j in range(len(arrays)):  # small-loop(one to three arrays)
        var k = arrays[j]
        if a[unsafe_offset=k] == 0 or (q[IP_DTYPES + k] & ~DEVICE_ARRAY_BIT) == FN_C128:
            continue
        if on_device(q[IP_DTYPES + k]):
            raise Error("TypeError: mojolearn.interpolate: real values on the device go with real derivatives at their ends; "
                        + "give the values as complex128")
        if len(addresses) == 0:
            for s in range(INTERPOLATE_FN_ADDRESSES):  # small-loop(the request's addresses)
                addresses.append(a[unsafe_offset=s])
        var count = 1
        for d in range(q[9 * k]):  # small-loop(the axes)
            count *= q[9 * k + 1 + d]
        held.append(_as_pairs(InterpArray(a[unsafe_offset=k], ip_one(count), False)))
        addresses[k] = InterpArray(held[len(held) - 1], ip_one(2 * count)).address
        q[IP_DTYPES + k] = FN_C128
    var rank = q[9 * arrays[0]]
    if axis_word >= 0:
        var axis = q[IP_P + axis_word]
        if axis < lowest - rank or axis > highest + rank:
            raise Error("ValueError: axis " + String(axis) + " is out of bounds for array of dimension " + String(rank))
        if axis < 0 and lowest == 0:  # (piece_coefficients refuses a negative one, in its own words)
            q[IP_P + axis_word] = axis - 1  # (counted from an end that is one axis further)
    for j in range(len(arrays)):  # small-loop(one to three arrays)
        var k = arrays[j]
        if (q[IP_DTYPES + k] & ~DEVICE_ARRAY_BIT) != FN_C128:
            continue
        var own = q[9 * k]
        if own > 7:
            raise Error("ValueError: mojolearn.interpolate: an array of complex values has at most 7 axes, got " + String(own))
        q[9 * k] = own + 1
        q[9 * k + 1 + own] = 2


def ip_outside_words(below: Float64, above: Float64, pairs: Bool) -> List[Float64]:
    """The words a point outside takes (OUT_WORDS): below and above for an even curve, then for an odd one, which of complex
    values (`pairs`) holds the second parts: a real number's is zero."""
    var words: List[Float64] = [below, above, below, above]
    if pairs:
        words[2] = 0.0
        words[3] = 0.0
    return words^


def ip_outside_given(address: Int, count: Int, cols: Int, pairs: Bool, refusal: String) raises -> List[Float64]:
    """`ip_outside_words` of fill values lent as an array (`count` float64 words at `address`): a row of two is a complex
    number, its real part first, and a list (`cols` 0) is of real ones; two of them are the value below and the one above."""
    var parts = max(cols, 1)
    var several = count // parts
    if several < 1 or several > 2 or cols == 1 or cols > 2 or (cols == 2 and not pairs):
        raise Error(refusal)
    var given = f64_ptr(address)
    var above = (several - 1) * parts
    var words = ip_outside_words(given[unsafe_offset=0], given[unsafe_offset=above], pairs)
    if cols == 2:
        words[2] = given[unsafe_offset=1]
        words[3] = given[unsafe_offset=above + 1]
    return words^


def ip_alloc(mut kept: LentAnswers, mut fields: FnResult, which: Int, var shape: List[Int], pairs: Bool) raises -> Int:
    """`kept.alloc`; pairs: of a complex128 field, the last of `shape` being its numbers' two parts."""
    if pairs:
        fields.dtypes[which] = FN_C128
        _ = shape.pop()
    return kept.alloc(fields, which, shape)


struct InterpArray(Copyable, Movable):
    """One array of the call: where its numbers are (0: none, or an empty one) and its extents."""
    var address: Int
    var dims: List[Int]
    var given: Bool
    #: whether it is device memory (lane w891): only an array its row marks "device_read", which its entry then hands to
    #: `InterpRun.load` and to checks that know it
    var lent: Bool
    #: whether its numbers are complex: the last of `dims` is then the two parts of one (`ip_pairs_axis`)
    var pairs: Bool

    def __init__(out self):
        """No array."""
        self.pairs = False
        self.address = 0
        self.dims = List[Int]()
        self.given = False
        self.lent = False

    def __init__(out self, a: FnIntPtr, q: FnIntPtr, k: Int):
        self.address = a[unsafe_offset=k]
        self.lent = on_device(q[unsafe_offset=IP_DTYPES + k])
        self.pairs = ip_is_pairs(q, k)
        self.dims = List[Int]()
        for d in range(q[unsafe_offset=9 * k]):  # small-loop(the axes: at most 8)
            self.dims.append(q[unsafe_offset=9 * k + 1 + d])
        self.given = a[unsafe_offset=k] != 0 or len(self.dims) > 0

    def __init__(out self, item: FnArray):
        """An item of an array list."""
        self.pairs = False
        self.address = item.address
        self.dims = item.dims.copy()
        self.given = True
        self.lent = on_device(item.dtype)

    def __init__(out self, address: Int, var dims: List[Int], lent: Bool):
        """Numbers of a function of this package's own: another array's, or a run's words (lent: on the device)."""
        self.pairs = False
        self.address = address
        self.dims = dims^
        self.given = True
        self.lent = lent

    def __init__(out self, values: List[Float64], var dims: List[Int]):
        """The numbers of a host list, which the caller names after the last read of them. (The one place where a list of this
        package becomes an address.)"""
        self.pairs = False
        self.address = Int(values.unsafe_ptr())
        self.dims = dims^
        self.given = True
        self.lent = False

    def count(self) -> Int:
        return ip_product(self.dims, 0, len(self.dims))

    @always_inline
    def f64(self) -> FnF64Ptr:
        """Its float64 elements, the caller's for the call. (The one place where a request's address becomes a pointer.)"""
        return FnF64Ptr(unsafe_from_address=self.address)

    @always_inline
    def i64(self) -> FnIntPtr:
        """Its int64 elements, the same way."""
        return FnIntPtr(unsafe_from_address=self.address)

    def numbers(self) raises -> List[Float64]:
        """Its numbers, copied once: the places of the data, which the checks and the plan of a fit read. (A lent array's come
        home: for the few functions that read a marked array as places in one form of their request, and for a refusal's text.)"""
        if self.lent and self.count() > 0:
            comptime if not MEMBER_ROUTE_COLUMN_HOST:
                return lent_home[DType.float64](self.address, self.count())
        return fn_numbers(self.address, self.count())


def ip_items(a: FnIntPtr, slot: Int) -> List[InterpArray]:
    """The arrays of the list at address word `slot` (core/fn_array_list.mojo), float64 as the call lends them; none where the
    list was not given."""
    var lent = fn_array_list(a[unsafe_offset=slot])
    var items = List[InterpArray](capacity=len(lent))
    for k in range(len(lent)):  # small-loop(the list's arrays)
        items.append(InterpArray(lent[k]))
    return items^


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
    if array.lent:
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            var marks = lent_marks[DType.uint64](process_ctx[STRUCTURED_CTX_SLOT](), array.address, array.count())
            if (marks & (LENT_NAN | LENT_INFINITE)) != 0:
                raise Error(text)
        return
    if array.count() > 0 and not host_all_finite_f64(array.f64(), array.count()):
        raise Error(text)


def ip_outside_at(x: FnF64Ptr, count: Int, low: Float64, high: Float64, step: Int = 1) -> Int:
    """The first of `count` points, `step` numbers apart, that is below `low` or above `high` (a NaN is neither); -1 where
    there is none. One split over the cores."""
    if count <= 0:
        return -1
    var tasks = max(host_predict_task_count_work(count, 2 * count), 1)
    var chunk = host_predict_chunk(count, tasks)
    var found = List[Int](length=tasks, fill=-1)

    def part(t: Int) {mut found, imm x, imm count, imm low, imm high, imm step, imm chunk}:
        for i in range(t * chunk, min((t + 1) * chunk, count)):  # parallel: this task's points
            if x[unsafe_offset=i * step] < low or x[unsafe_offset=i * step] > high:
                found[t] = i
                return

    host_parallelize(part, tasks, 2 * count)
    for t in range(tasks):  # small-loop(one word a task)
        if found[t] >= 0:
            return found[t]
    return -1


def ip_outside(x: InterpArray, first: Int, step: Int, count: Int, low: Float64, high: Float64) raises -> Bool:
    """Whether one of the `count` numbers of x, `step` apart from the `first` on, lies below `low` or above `high`; a lent
    array is asked where it lies."""
    if x.lent:
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            return lent_outside(x.address, count, first, step, low, high)
    return ip_outside_at(x.f64().unsafe_offset(first), count, low, high, step) >= 0


def ip_ends[DEVICE: Bool](y: InterpArray, at: Middle, mut held: List[Float64], mut along: Int) raises -> FnF64Ptr:
    """The values (before, along, after) whose first and last row along the axis are those of y: y itself, or, of a lent array,
    the two rows alone, brought to the host into `held` (the caller names it after its last read)."""
    if not y.lent:
        along = at.n
        return y.f64()
    var count = at.n * at.curves()
    var run = InterpRun[DEVICE](count + 2 * at.curves())
    run.load(0, y.address, count, True)
    var places: List[Int32] = [Int32(0), Int32(at.n - 1)]
    run.lay_places(places^)
    run.run[IC_TAKE](2 * at.curves(), 1, InterpArgs(0, count, 0, 0, at.n, 2, 0, 0, 0, at.after))
    held = run.values(count, 2 * at.curves())
    along = 2
    return InterpArray(held, ip_one(2 * at.curves())).f64()


def ip_ranges_of(points: InterpArray, n: Int, d: Int, mut low: List[Float64], mut high: List[Float64]) raises:
    """`ip_ranges` of a request's points; of lent ones the least and the greatest of each block of points come home, and those
    of the blocks are the points'."""
    if not points.lent:
        ip_ranges(points.f64(), n, d, low, high)
        return
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        var blocks = (n + RANGE_BLOCK - 1) // RANGE_BLOCK
        var run = InterpRun[True](n * d + 2 * blocks * d)
        run.load(0, points.address, n * d, True)
        run.run[IC_RANGE_PART](blocks * d, 2 * RANGE_BLOCK, InterpArgs(0, n, d, n * d, blocks))
        var pairs = run.values(n * d, 2 * blocks * d)
        low = List[Float64](length=d, fill=0.0)
        high = List[Float64](length=d, fill=0.0)
        for e in range(d):  # small-loop(the coordinates), then two numbers a block of RANGE_BLOCK points
            low[e] = pairs[2 * e * blocks]
            high[e] = pairs[2 * e * blocks + 1]
            for b in range(1, blocks):
                low[e] = min(low[e], pairs[2 * (e * blocks + b)])
                high[e] = max(high[e], pairs[2 * (e * blocks + b) + 1])


struct Held[DEVICE: Bool](Movable):
    """`count` numbers of an answer where they were made: the words from `at` on of the run that made them, which goes along,
    or a host list (no run). `write` hands them to their field once, whichever side that is on: no list in between."""
    var run: List[InterpRun[Self.DEVICE]]
    var at: Int
    var count: Int
    var words: List[Float64]

    def __init__(out self):
        """None."""
        self.run = List[InterpRun[Self.DEVICE]]()
        self.at = 0
        self.count = 0
        self.words = List[Float64]()

    def __init__(out self, var words: List[Float64]):
        self.run = List[InterpRun[Self.DEVICE]]()
        self.at = 0
        self.count = len(words)
        self.words = words^

    def __init__(out self, var run: InterpRun[Self.DEVICE], at: Int, count: Int):
        self.run = List[InterpRun[Self.DEVICE]]()
        self.run.append(run^)
        self.at = at
        self.count = count
        self.words = List[Float64]()

    def write(mut self, mut kept: LentAnswers, mut fields: FnResult, which: Int, shape: List[Int], padded: Int = 0) raises:
        """Field `which` of `shape`, the numbers and `padded` zeros behind them. A list's stay on the host. Waits."""
        if len(self.run) == 0:
            self.words.resize(self.count + padded, 0.0)
            ip_write(fields, which, self.words, shape)
            return
        var dst = kept.alloc(fields, which, shape)
        self.run[0].take_rows(self.at, self.count, self.count + padded, 1, dst, kept.there)

    def turn(mut self, rows: Int, columns: Int, there: Bool) raises:
        """The numbers, `columns` a row, as one column a row (coefficients: a curve a row). `there`: they are wanted on the
        device they were made on, and one launch turns them; else they come home for their field anyway, and one pass over
        them there does."""
        if columns == 1:
            return
        if not there or len(self.run) == 0:
            var given = List[Float64]()
            if len(self.run) == 0:
                swap(given, self.words)
            else:
                given = self.run[0].values(self.at, self.count)
            var made = List[Float64](length=self.count, fill=0.0)
            for j in range(columns):  # PACK: the curves
                for i in range(rows):
                    made[j * rows + i] = given[i * columns + j]
            self.run.clear()  # (`values` waited)
            self.words = made^
            self.at = 0
            return
        var turned = InterpRun[Self.DEVICE](2 * self.count)
        turned.load(0, self.run[0].address(self.at), self.count, Self.DEVICE)
        turned.run[IC_AXIS](self.count, 4, InterpArgs(0, self.count, 0, 0, 0, 0, 0, 0, columns, 1, rows))
        turned.finish()
        self.run[0] = turned^
        self.at = self.count

    def lay(self, mut run: InterpRun[Self.DEVICE], at: Int) raises:
        """The numbers to the words of another run from `at` on; this value is named (`keep`) after that run's wait."""
        if len(self.run) == 0:
            run.put(at, self.words.copy())
        else:
            run.load(at, self.run[0].address(self.at), self.count, Self.DEVICE)

    def keep(self):
        """Named after the wait of the last run that reads the numbers."""
        pass

    def numbers(mut self) raises -> List[Float64]:
        """The numbers on the host, for a next step that is made there. Waits."""
        if len(self.run) == 0:
            return self.words.copy()
        return self.run[0].values(self.at, self.count)


def ip_ranges(p: FnF64Ptr, n: Int, d: Int, mut low: List[Float64], mut high: List[Float64]):
    """The least and the greatest of each coordinate of n >= 1 points of d finite numbers. One task a coordinate."""
    var lows = List[Float64](length=d, fill=0.0)
    var highs = List[Float64](length=d, fill=0.0)

    def coordinate(e: Int) {mut lows, mut highs, imm p, imm n, imm d}:
        var least = p[unsafe_offset=e]
        var most = p[unsafe_offset=e]
        for i in range(1, n):  # parallel: this task's coordinate
            least = min(least, p[unsafe_offset=i * d + e])
            most = max(most, p[unsafe_offset=i * d + e])
        lows[e] = least
        highs[e] = most

    host_parallelize(coordinate, d, 2 * n * d)
    low = lows^
    high = highs^


#: scipy's refusal of points of another number of coordinates than the data's
comptime IP_OTHER_AXES = "ValueError: number of dimensions in xi does not match x"


def ip_asked_shape(asked: InterpArray, d: Int, mut shape: List[Int]) raises -> Int:
    """How many points of d coordinates (..., d) holds, `shape` its extents before the last; a 1-D array is one point of d
    numbers, or with d 1 as many points on a line."""
    var rank = len(asked.dims)
    var total = asked.count()
    if d == 1 and (rank <= 1 or asked.dims[rank - 1] != 1):
        shape = asked.dims.copy()
        return total
    if rank == 0 or asked.dims[rank - 1] != d:
        raise Error(IP_OTHER_AXES)
    shape = List[Int]()
    for e in range(rank - 1):  # small-loop(the axes)
        shape.append(asked.dims[e])
    return total // d


struct Asked(Movable):
    """The points asked for, scipy's xi: one array (..., d), or a tuple of d coordinate arrays that broadcast against one
    another. The request gives them as an ARRAY LIST at address `slot` (`ip_items`); one item is the array itself."""
    var parts: List[InterpArray]
    var given: Bool
    #: the points' extents, how many points, and (a tuple's) each coordinate's step along each extent (`settle`)
    var shape: List[Int]
    var count: Int
    var steps: List[List[Int]]

    def __init__(out self, a: FnIntPtr, slot: Int):
        self.parts = ip_items(a, slot)
        self.given = a[unsafe_offset=slot] != 0
        self.shape = List[Int]()
        self.count = 0
        self.steps = List[List[Int]]()

    def __init__(out self, points: InterpArray):
        """One array that is no list in its request (rbf_interpolator's points)."""
        self.parts = List[InterpArray]()
        self.parts.append(points.copy())
        self.given = points.given
        self.shape = List[Int]()
        self.count = 0
        self.steps = List[List[Int]]()

    def needed(self, where: String) raises:
        if len(self.parts) == 0:
            raise Error("TypeError: " + where + ": xi is required")

    def several(self) -> Bool:
        return len(self.parts) > 1

    def settle(mut self, d: Int) raises:
        """`shape` and `count` for points of d coordinates."""
        if not self.several():
            var shape = List[Int]()
            self.count = ip_asked_shape(self.parts[0], d, shape)
            self.shape = shape^
            return
        if len(self.parts) != d:
            raise Error(IP_OTHER_AXES)
        var rank = 0
        for k in range(d):  # small-loop(the coordinates)
            rank = max(rank, len(self.parts[k].dims))
        self.shape = List[Int](length=rank, fill=1)
        for e in range(rank):  # small-loop(the axes: at most 8), then the coordinates: NumPy's order and words
            var set_by = 0
            for k in range(d):  # small-loop(the coordinates)
                ref dims = self.parts[k].dims
                var own = e - (rank - len(dims))
                if own < 0 or dims[own] == 1 or dims[own] == self.shape[e]:
                    continue
                if self.shape[e] != 1:
                    raise Error("ValueError: shape mismatch: objects cannot be broadcast to a single shape.  Mismatch is "
                                + "between arg " + String(set_by) + " with shape " + fn_shape_text(self.parts[set_by].dims)
                                + " and arg " + String(k) + " with shape " + fn_shape_text(dims) + ".")
                self.shape[e] = dims[own]
                set_by = k
        self.count = ip_product(self.shape, 0, len(self.shape))
        for k in range(d):  # small-loop(the coordinates)
            ref dims = self.parts[k].dims
            var lead = len(self.shape) - len(dims)
            var own = List[Int](length=len(self.shape), fill=0)
            var step = 1
            for back in range(len(dims)):  # small-loop(the axes: at most 8)
                var e = len(dims) - 1 - back
                own[lead + e] = 0 if dims[e] == 1 else step
                step *= dims[e]
            self.steps.append(own^)

    def lent(self) -> Bool:
        """Whether one of the arrays lies on the device."""
        for k in range(len(self.parts)):  # small-loop(the arrays)
            if self.parts[k].lent:
                return True
        return False

    def finite(self, text: String) raises:
        """The refusal `text` where a coordinate is not finite."""
        for k in range(len(self.parts)):  # small-loop(the arrays)
            ip_finite(self.parts[k], text)

    def outside(self, e: Int, d: Int, low: Float64, high: Float64) raises -> Bool:
        """Whether a point's coordinate e lies below `low` or above `high`."""
        if self.several():
            return self.count > 0 and ip_outside(self.parts[e], 0, 1, self.parts[e].count(), low, high)
        return ip_outside(self.parts[0], e, d, self.count, low, high)

    def room(self) -> Int:
        """The words `lay` works in: a tuple's arrays, and their extents and steps."""
        if not self.several():
            return 0
        var words = 2 * len(self.shape) * len(self.parts)
        for k in range(len(self.parts)):  # small-loop(the arrays)
            words += self.parts[k].count()
        return words

    def lay[DEVICE: Bool](self, mut run: InterpRun[DEVICE], to_at: Int, at: Int) raises:
        """The points' coordinates, point after point, to the words from to_at on; `room` words from `at` on. A tuple's
        arrays go up as they are and are brought together by the run's own launch."""
        var d = len(self.parts)
        if d == 1:
            run.load(to_at, self.parts[0].address, self.parts[0].count(), self.parts[0].lent)
            return
        var rank = len(self.shape)
        var next_at = at
        for k in range(d):  # driver-loop: over the coordinates
            var words = List[Float64](capacity=2 * rank)
            for e in range(rank):  # small-loop(the axes: at most 8)
                words.append(Float64(self.shape[e]))
            for e in range(rank):  # small-loop(the axes: at most 8)
                words.append(Float64(self.steps[k][e]))
            run.put(next_at, words^)
            run.load(next_at + 2 * rank, self.parts[k].address, self.parts[k].count(), self.parts[k].lent)
            run.run[IC_STACK](self.count, 4 + 4 * rank, InterpArgs(next_at + 2 * rank, to_at + k, next_at, rank, d))
            next_at += 2 * rank + self.parts[k].count()


def ip_rows_within(array: InterpArray, count: Int, low: Int, high: Int) raises -> Bool:
    """Whether every one of an array's `count` int64 numbers lies in low .. high - 1. One split over the cores, or, of a lent
    array, one launch."""
    if count <= 0:
        return True
    if array.lent:
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            return not lent_rows_outside(array.address, count, low, high)
    var x = array.i64()
    var tasks = max(host_predict_task_count_work(count, count), 1)
    var chunk = host_predict_chunk(count, tasks)
    var found = List[Int](length=tasks, fill=0)

    def part(t: Int) {mut found, imm x, imm count, imm low, imm high, imm chunk}:
        for i in range(t * chunk, min((t + 1) * chunk, count)):  # parallel: this task's numbers
            if x[unsafe_offset=i] < low or x[unsafe_offset=i] >= high:
                found[t] = 1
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
        dst[unsafe_offset=k] = values[k]


def ip_ran_on_cpu(mut fields: FnResult, why: String):
    """The call's body ran on the CPU: `why`, one clause. Nothing in a CPU library, which runs every call there; no notice, for
    a few numbers are no array work (core/host_ran.mojo A FUNCTION OF A FEW NUMBERS)."""
    comptime if HOST_RAN_REPORTS:
        result_ran_on_cpu(fields.fields, why)


def ip_one(n: Int) -> List[Int]:
    """The shape (n,)."""
    return List[Int](length=1, fill=n)
