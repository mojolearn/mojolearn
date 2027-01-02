# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE REQUEST of the table "mojolearn.flow.functions.v1" (core/schema/functions/pde_flow.json) and what its entries share.

  addresses  array k at k (A_*), float32; A_LENGTH a tuple's numbers (float64)
  ints       array k's rank at k and its extents from 8 + 8 k on, its dtype word at I_DTYPE + k; I_*
  floats     F_*

An array the call lends on the device is read there, and then the answers stay there. Once a call each; no state. Unsafe memory operations: the
typed views of addresses the call lends, by core/fn_f5_shared.mojo."""
from checks.numerics import _nd_inf
from cde.request import lead_of, same_shape
from core.device_lent import LENT_INFINITE, LENT_NAN, LENT_NEGATIVE, lent_marks, publish_words
from core.device_write import on_device
from core.fn_f5_shared import F5FloatPtr, F5IntPtr, f5_count, f5_floats, f5_shape_text, f5_singles
from core.host_finite_scan import host_all_finite_f32
from core.member_dtypes import MEMBER_F32
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.session_context import sequence_ctx
from flow.mode_steps import rows_summed
from optimize.fn_shared import opt_shape
from stiff.column import DPtr, FPtr, IPtr, StiffArgs, StiffCell, StiffColumn, StiffWords

comptime FLOW_FN_ADDRESSES = 9
comptime FLOW_FN_INTS = 92
comptime FLOW_FN_FLOATS = 3

comptime A_FIELD = 0
comptime A_RATE = 1     # the viscosity, the diffusivity
comptime A_FORCING = 2
comptime A_GRAD = 3     # the given gradients
comptime A_GRAD_MORE = 4
comptime A_ARGS = 5
comptime A_VELOCITY = 6       # an advection's
comptime A_GRAD_ENERGY = 6    # of a Navier-Stokes transpose
comptime A_GRAD_ENSTROPHY = 7
comptime A_GAMMA = 5          # finite_volume's three
comptime A_GRAVITY = 6
comptime A_CORIOLIS = 7
comptime A_LENGTH = 8  # (float64, no array: no rank, no dtype word)

comptime I_DTYPE = 72
comptime I_STEPS = 80
comptime I_METHOD = 81
comptime I_EVERY = 82        # checkpoint_every, -1: None
comptime I_LENGTH_GIVEN = 83  # 1: a tuple, a number an axis
comptime I_LENGTH_COUNT = 84
comptime I_WITH_RATE = 85    # 1: the gradient in the rate is asked
comptime I_PROGRAM = 86      # the reaction's or the forcing's handle, 0: none
comptime I_AXES = 87         # the grid's axes
comptime I_CLOSURE = 88      # the Navier-Stokes functions': a closure's handle, 0: none
comptime I_SYSTEM = 88      # finite_volume's: flow/fluxes.mojo SYSTEM_*, FLUX_*, EDGE_*, and volumes.mojo SIDES_*
comptime I_FLUX = 89
comptime I_EDGE = 90
comptime I_SIDES = 91

comptime F_DT = 0
comptime F_LENGTH = 1
comptime F_TOL = 2       # darcy's


struct Given(Copyable, Movable):
    """One array of a call."""

    var address: Int  # 0: not given
    var shape: List[Int]
    var there: Bool
    var count: Int

    def __init__(out self, a: F5IntPtr, q: F5IntPtr, k: Int) raises:
        self.address = a[unsafe_offset=k]
        self.shape = List[Int]()
        self.there = False
        self.count = 0
        if self.address != 0:
            self.shape = opt_shape(q, k)
            self.there = on_device(q[unsafe_offset=I_DTYPE + k])
            self.count = f5_count(self.shape)

    def checked(self, name: String, where: String, signed: Bool) raises:
        """Refused where a number is not finite, or below 0 where it may not be (`signed`). One launch of a lent array and its one word home."""
        var bad = False
        var below = False
        if self.there:
            comptime if not MEMBER_ROUTE_COLUMN_HOST:
                var marks = lent_marks(sequence_ctx(), self.address, self.count)
                bad = (marks & (LENT_NAN | LENT_INFINITE)) != 0
                below = not signed and (marks & LENT_NEGATIVE) != 0
        else:
            bad = not host_all_finite_f32(f5_singles(self.address), self.count)
            if not signed:
                for k in range(self.count):  # admission: a rate for each member or part
                    below = below or f5_singles(self.address)[unsafe_offset=k] < Float32(0)
        if bad:
            raise Error("ValueError: " + where + ": every number of " + name + " must be finite")
        if below:
            raise Error("ValueError: " + where + ": " + name + " must be >= 0")


def refuse_shape(given: Given, name: String, wanted: String, where: String) raises:
    raise Error("ValueError: " + where + ": " + name + " must have " + wanted + ", got shape " + f5_shape_text(given.shape))


def positive(value: Float64, name: String, where: String) raises -> Float64:
    if not (value > 0.0) or not (Float32(value) < _nd_inf()):
        raise Error("ValueError: " + where + ": " + name + " must be positive and finite, got " + String(value))
    return value


def lengths(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, axes: Int, where: String) raises -> List[Float64]:
    """The box's sides, one an axis of the array in its order."""
    var made = List[Float64]()
    if q[unsafe_offset=I_LENGTH_GIVEN] == 0:
        var side = positive(f[unsafe_offset=F_LENGTH], "length", where)
        for _ in range(axes):  # small-loop(the axes)
            made.append(side)
        return made^
    if q[unsafe_offset=I_LENGTH_COUNT] != axes:
        raise Error("ValueError: " + where + ": length has " + String(q[unsafe_offset=I_LENGTH_COUNT]) + " entries; the grid has " + String(axes)
                    + " axes")
    var src = f5_floats(a[unsafe_offset=A_LENGTH])
    for k in range(axes):  # small-loop(the axes)
        made.append(positive(src[unsafe_offset=k], "length", where))
    return made^


def args_read(args: Given, lead: List[Int], where: String, mut nargs: Int) raises -> Bool:
    """The count of a program's numbers after the time and the values, 0 where none is given; whether each member has its own."""
    nargs = 0
    if args.address == 0:
        return False
    var rank = len(args.shape)
    if rank == 1:
        nargs = args.shape[0]
        return False
    if rank != len(lead) + 1 or not same_shape(lead_of(args.shape, 1), lead):
        refuse_shape(args, "args", "the shape (count,), or a row for each member of the batch", where)
    nargs = args.shape[rank - 1]
    return True


def grid_checked(shape: List[Int], name: String, where: String) raises:
    """Four points an axis or more: with fewer the two-thirds rule keeps the mean alone."""
    var points = 1
    for k in range(len(shape)):  # small-loop(the axes)
        if shape[k] < 4:
            raise Error("ValueError: " + where + ": " + name + " needs at least 4 points on every axis of the grid, got " + f5_shape_text(shape))
        points *= shape[k]
    if points > 1 << 27:
        raise Error("ValueError: " + where + ": the grid of " + name + " has more than 2**27 points")


def axes_of(q: F5IntPtr, where: String) raises -> Int:
    var axes = q[unsafe_offset=I_AXES]
    if axes < 1 or axes > 3:
        raise Error("ValueError: " + where + ": grid_axes must be 1, 2 or 3, got " + String(axes))
    return axes


def steps_of(q: F5IntPtr, where: String) raises -> Int:
    var steps = q[unsafe_offset=I_STEPS]
    if steps < 0:
        raise Error("ValueError: " + where + ": steps must be >= 0, got " + String(steps))
    return steps


def every_of(q: F5IntPtr, where: String) raises -> Int:
    """checkpoint_every, 0 for None."""
    var every = q[unsafe_offset=I_EVERY]
    if every == -1:
        return 0
    if every < 1:
        raise Error("ValueError: " + where + ": checkpoint_every must be >= 1 or None, got " + String(every))
    return every


struct NotAbove(StiffCell):
    """a = 1 where b's number is not above s0: rows of n numbers, i0 words from one to the next."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        var row = u // g.n
        a[unsafe_offset=u] = Float32(0) if b[unsafe_offset=row * g.i0 + u - row * g.n] > g.s0 else Float32(1)


def above[DEVICE: Bool](mut col: StiffColumn[DEVICE], words: Int, rows: Int, wide: Int, apart: Int, floor: Int, name: String, where: String) raises:
    """Refused where one of `rows` rows of `wide` numbers on the column, `apart` words from one to the next, is not above `floor`. Once a call, before its
    steps: a launch, a sum and its one word home."""
    var marks = col.rent(rows * wide)
    col.cells[NotAbove](rows * wide, 1, StiffArgs(n=wide, i0=apart, s0=Float32(floor)), StiffWords(a=marks, b=words))
    var told = col.home(rows_summed(col, marks, 1, rows * wide), 1)
    if told[0] > Float32(0):
        raise Error("ValueError: " + where + ": " + name + " must be above " + String(floor))


def by_member_or_one(given: Given, lead: List[Int], name: String, where: String) raises:
    if given.count != 1 and not same_shape(given.shape, lead):
        refuse_shape(given, name, "one number, or the axes of the batch", where)


def lent_words[DEVICE: Bool](mut col: StiffColumn[DEVICE], given: Given) raises -> Int:
    """Where the column reads an array: where it lies, or the one upload of the host's."""
    comptime if DEVICE:
        if not given.there:
            var at = col.rent(given.count)
            col.take(given.address, False, given.count, at)
            return at
    return given.address


def answer_words[DEVICE: Bool](mut col: StiffColumn[DEVICE], at: Int, count: Int, there: Bool) raises -> Int:
    """Where the column writes an answer whose words are at `at`: there, or in words that `landed` brings home."""
    comptime if DEVICE:
        if not there:
            return col.rent(count)
    return at


def landed[DEVICE: Bool](mut col: StiffColumn[DEVICE], words: Int, at: Int, count: Int, there: Bool) raises:
    """The end of an answer. The caller waits after the last one."""
    comptime if DEVICE:
        if there:
            publish_words(col.ctx[0], at, count, MEMBER_F32)
        else:
            col.home_into(words, count, at)
