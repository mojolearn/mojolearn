# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE REQUEST of the table "mojolearn.cde.functions.v1" (core/schema/functions/cde.json) and what its entries share: the arrays' shapes,
the knots, a path's own shape, the answers' fields.

  addresses 0 the series or the path (float32), 1 z0, 2 args or the model's weights, 3 the given gradient, 6 the targets (float32);
            4 the knots, 5 the times asked for (float64)
  ints      k array k's rank, 8 + 8 k .. its extents, 64 + k its dtype word (_I_*, below)
  floats    F_*

Python-free; no state; each function of this file a handful of times a call."""
from checks.numerics import _nd_inf
from core.device_lent import LENT_INFINITE, LENT_NAN, LentAnswers, lent_marks
from core.device_write import on_device
from core.fn_f5_shared import F5IntPtr, f5_addr, f5_count, f5_field, f5_floats, f5_mint, f5_shape_text, f5_singles
from core.host_finite_scan import host_all_finite_f32
from core.member_dtypes import MEMBER_F32, MEMBER_F64
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.result_store import ResultArray
from core.session_context import sequence_ctx
from optimize.fn_shared import opt_shape

comptime CDE_FN_ADDRESSES = 7
comptime CDE_FN_INTS = 94
comptime CDE_FN_FLOATS = 8

comptime A_X = 0
comptime A_Z0 = 1
comptime A_ARGS = 2
comptime A_GIVEN = 3
comptime A_GRID = 4
comptime A_TIMES = 5
comptime A_TARGETS = 6

comptime I_DTYPE = 64
comptime I_FUNC = 71
comptime I_LINEAR = 72       # interpolation: 0 'cubic', 1 'linear'
comptime I_METHOD = 73       # METHOD_*
comptime I_KIND = 74         # whose transpose: cde/path_cells.mojo FIT_*, a rectilinear path by I_RECT_GIVEN
comptime I_RECT_GIVEN = 75
comptime I_RECT = 76
comptime I_NU = 77
comptime I_WITH_X = 78       # 1: the path's gradient too
comptime I_ADJOINT = 79      # 0 'discrete' or False, 1 'continuous', 2 True
comptime I_STEP_GIVEN = 80
comptime I_FIRST_GIVEN = 81
comptime I_DEPTH = 82
comptime I_CHANNELS = 83     # the model's sizes
comptime I_HIDDEN = 84
comptime I_OUTPUTS = 85
comptime I_WIDTH = 86
comptime I_LOSS = 87
comptime I_EPOCHS = 88
comptime I_BATCH = 89
comptime I_SEED_GIVEN = 90
comptime I_SEED = 91
comptime I_ANSWERS_THERE = 92
comptime I_BATCH_GIVEN = 93

comptime F_RTOL = 0
comptime F_ATOL = 1
comptime F_STEP = 2
comptime F_FIRST = 3
comptime F_MAX = 4
comptime F_WINDOW = 5
comptime F_RATE = 6
comptime F_DECAY = 7


def given_there(a: F5IntPtr, q: F5IntPtr, k: Int) -> Bool:
    """Whether array k is given and lies on the device."""
    return a[unsafe_offset=k] != 0 and on_device(q[unsafe_offset=I_DTYPE + k])


def all_finite(address: Int, count: Int, there: Bool) raises -> Bool:
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if there and count > 0:
            return (lent_marks(sequence_ctx(), address, count) & (LENT_NAN | LENT_INFINITE)) == 0
    return host_all_finite_f32(f5_singles(address), count)


def same_shape(a: List[Int], b: List[Int]) -> Bool:
    if len(a) != len(b):
        return False
    for k in range(len(a)):  # small-loop(the axes)
        if a[k] != b[k]:
            return False
    return True


def lead_of(shape: List[Int], core: Int) -> List[Int]:
    """The axes before the last `core` ones."""
    var lead = List[Int]()
    for k in range(len(shape) - core):  # small-loop(the axes)
        lead.append(shape[k])
    return lead^


def joined(lead: List[Int], rest: List[Int]) -> List[Int]:
    var shape = lead.copy()
    shape.extend(rest.copy())
    return shape^


struct Grid(Copyable, Movable):
    """The path's knots, and as the kernels read them: float32 times since the first, and the pieces' lengths."""

    var times: List[Float64]
    var since: List[Float32]
    var widths: List[Float32]

    def __init__(out self, a: F5IntPtr, q: F5IntPtr, l: Int, where: String) raises:
        """The `l` numbers given as t, or 0, 1, .. l - 1."""
        self.times = List[Float64](capacity=l)
        self.since = List[Float32](capacity=l)
        self.widths = List[Float32](capacity=l)
        if a[unsafe_offset=A_GRID] != 0:
            var shape = opt_shape(q, A_GRID)
            if len(shape) != 1 or shape[0] != l:
                raise Error("ValueError: " + where + ": the path's times must hold one for each of its " + String(l) + " knots, got shape "
                            + f5_shape_text(shape))
            var src = f5_floats(a[unsafe_offset=A_GRID])
            for k in range(l):  # admission: the knots
                self.times.append(src[unsafe_offset=k])
        else:
            for k in range(l):  # admission: the knots
                self.times.append(Float64(k))
        for k in range(l):  # admission: the knots
            var off = Float32(self.times[k] - self.times[0])
            if not (abs(off) < _nd_inf()) or not (abs(Float32(self.times[k])) < _nd_inf()):
                raise Error("ValueError: " + where + ": the path's times must be finite float32 numbers")
            if k > 0:
                var wide = Float32(self.times[k] - self.times[k - 1])
                if not (off > self.since[k - 1]) or not (wide >= Float32(1.1754943508222875e-38)):
                    raise Error("ValueError: " + where + ": the path's times must increase strictly, by more than float32 resolves")
                self.widths.append(wide)
            self.since.append(off)

    def piece(self, t: Float64) -> Int:
        """The piece that holds the time t: the first or the last one where t lies outside the knots."""
        var low = 0
        var high = len(self.times) - 2
        while low < high:  # small-loop(a bisection)
            var middle = (low + high + 1) // 2
            if self.times[middle] <= t:
                low = middle
            else:
                high = middle - 1
        return low


struct PathShape(Copyable, Movable):
    """A path's coefficients as an array: `lead` the axes of the batch."""

    var lead: List[Int]
    var linear: Bool
    var knots: Int
    var channels: Int
    var words: Int  # of one path

    def __init__(out self, shape: List[Int], linear: Bool, name: String, where: String) raises:
        self.lead = List[Int]()
        self.linear = linear
        self.knots = 0
        self.channels = 0
        self.words = 0
        if len(shape) < 2:
            raise Error("ValueError: " + where + ": " + name + " must be a path's coefficients, (..., rows, channels), got shape " + f5_shape_text(shape))
        var rows = shape[len(shape) - 2]
        var wide = shape[len(shape) - 1]
        if linear:
            if rows < 2 or wide < 1:
                raise Error("ValueError: " + where + ": a path with interpolation='linear' has two rows or more, one a knot, got shape "
                            + f5_shape_text(shape))
            self.knots = rows
            self.channels = wide
        else:
            if rows < 1 or wide < 4 or wide % 4 != 0:
                raise Error("ValueError: " + where + ": a path with interpolation='cubic' has 4 numbers a channel in each piece, (..., knots - 1, "
                            + "4 channels), as natural_cubic_coeffs answers it, got shape " + f5_shape_text(shape)
                            + "; linear_interpolation_coeffs' path needs interpolation='linear'")
            self.knots = rows + 1
            self.channels = wide // 4
        self.words = rows * wide
        self.lead = lead_of(shape, 2)


struct Answers(Movable):
    """The call's fields in their order, each float32 one on the device where the call was lent an array there."""

    var fields: List[ResultArray]
    var made: LentAnswers
    var there: Bool

    def __init__(out self, there: Bool):
        self.fields = List[ResultArray]()
        self.made = LentAnswers(there)
        self.there = there

    def place(mut self, name: String, shape: List[Int]) raises -> Int:
        """The address of one more field."""
        if self.there and f5_count(shape) > 0:
            return self.made.make(name.copy(), MEMBER_F32, shape, 4 * f5_count(shape), len(self.fields))
        return self.numbers(name, MEMBER_F32, shape)

    def numbers(mut self, name: String, dtype: Int, shape: List[Int]) raises -> Int:
        """One more field on the host in every call."""
        self.fields.append(f5_field(name.copy(), dtype, shape, False))
        return f5_addr(self.fields[len(self.fields) - 1])

    def times(mut self, name: String, grid: Grid) raises:
        var at = self.numbers(name, MEMBER_F64, List[Int](length=1, fill=len(grid.times)))
        for k in range(len(grid.times)):  # PACK: the knots
            f5_floats(at)[unsafe_offset=k] = grid.times[k]

    def mint(mut self, result: Int) raises:
        self.made.give_into(self.fields)
        var fields = List[ResultArray]()
        swap(fields, self.fields)
        f5_mint(fields^, result)
