# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE REQUEST of the table "mojolearn.flow.functions.v2" (core/schema/functions/pde_flow.json) and what its entries share. v2 (lane w1471): the
ints end with the dtype's word, so the floats stand one word later than v1's.

  addresses  array k at k (A_*), float32, float64, int32 or int64; A_LENGTH a tuple's numbers (float64)
  ints       array k's rank at k and its extents from 8 + 8 k on, its dtype word at I_DTYPE + k; I_*
  floats     F_*

THE WORD W of a call (I_WORD): float32, or with dtype='float64' a binary64 in 64 bits (pkpd/width_steps.mojo), chosen once by flow/flow_entry.mojo. Every
step, sum and answer of a call is of that word; an array of another dtype is converted once, where it lies (`Given`, core/given_words.mojo).

An array the call lends on the device is read there, and then the answers stay there. Once a call each; no state. Unsafe memory operations: the
typed views of addresses the call lends, by core/fn_f5_shared.mojo and optimize/stepper_call.mojo."""
from cde.request import Answers, all_finite, lead_of, same_shape
from core.device_lent import LENT_INFINITE, LENT_NAN, LENT_NEGATIVE, lent_marks, publish_words
from core.device_write import on_device
from core.fn_f5_shared import F5FloatPtr, F5IntPtr, f5_count, f5_floats, f5_shape_text
from core.given_words import NumbersInWord
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.session_context import sequence_ctx
from core.width_words import ugt, ult, unum, upos_inf
from flow.mode_steps import rows_summed
from optimize.fn_shared import opt_shape
from optimize.stepper_call import STEPPER_FLOAT64, stepper_dtype, stepper_words
from pkpd.width_steps import WPtr, oword
from stiff.column import DPtr, IPtr, StiffArgsOf, StiffColumn, StiffWordCell, StiffWords

comptime FLOW_FN_ADDRESSES = 9
comptime FLOW_FN_INTS = 93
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
comptime I_WORD = 92         # dtype: 0 None, 1 'float32', 2 'float64'

comptime F_DT = 0
comptime F_LENGTH = 1
comptime F_TOL = 2       # darcy's


@always_inline
def asks_wide(q: F5IntPtr) -> Bool:
    """Whether the call asked for float64."""
    return q[unsafe_offset=I_WORD] == STEPPER_FLOAT64


struct Given[W: DType](Movable):
    """One array of a call in its word W. The value owns what a conversion made, so it is named again after the run that reads it."""

    var held: NumbersInWord[Self.W]
    var address: Int  # 0: not given
    var shape: List[Int]
    var there: Bool
    var count: Int

    def __init__(out self, a: F5IntPtr, q: F5IntPtr, k: Int) raises:
        self.shape = List[Int]()
        self.there = False
        self.count = 0
        if a[unsafe_offset=k] != 0:
            self.shape = opt_shape(q, k)
            self.there = on_device(q[unsafe_offset=I_DTYPE + k])
            self.count = f5_count(self.shape)
        var wide = self.count // self.shape[0] if len(self.shape) > 0 and self.shape[0] > 0 else 1
        self.held = NumbersInWord[Self.W](a[unsafe_offset=k], self.count, q[unsafe_offset=I_DTYPE + k], wide)
        self.address = self.held.address

    def checked(self, name: String, where: String, signed: Bool) raises:
        """Refused where a number is not finite, or below 0 where it may not be (`signed`). One launch of a lent array and its one word home."""
        var bad = False
        var below = False
        if self.there:
            comptime if not MEMBER_ROUTE_COLUMN_HOST:
                var marks = lent_marks[DType.uint64 if Self.W == DType.uint64 else DType.uint32](sequence_ctx(), self.address, self.count)
                bad = (marks & (LENT_NAN | LENT_INFINITE)) != 0
                below = not signed and (marks & LENT_NEGATIVE) != 0
        else:
            bad = not all_finite[Self.W](self.address, self.count, False)
            if not signed:
                for k in range(self.count):  # admission: a rate for each member or part
                    below = below or ult(stepper_words[Self.W](self.address)[unsafe_offset=k], unum[Self.W, 0.0]())
        if bad:
            raise Error("ValueError: " + where + ": every number of " + name + " must be finite")
        if below:
            raise Error("ValueError: " + where + ": " + name + " must be >= 0")


struct FlowAnswers[W: DType](Movable):
    """The call's answers (cde/request.mojo `Answers`), every one of its word W."""

    var held: Answers

    def __init__(out self, there: Bool):
        self.held = Answers(there)

    def place(mut self, name: String, shape: List[Int]) raises -> Int:
        """The address of one more answer."""
        return self.held.place[Self.W](name, shape)

    def mint(mut self, result: Int) raises:
        self.held.mint(result)


def refuse_shape[W: DType, //](given: Given[W], name: String, wanted: String, where: String) raises:
    raise Error("ValueError: " + where + ": " + name + " must have " + wanted + ", got shape " + f5_shape_text(given.shape))


def positive[W: DType](value: Float64, name: String, where: String) raises -> Float64:
    """A number that is above 0, and below the infinity of the word W."""
    if not (value > 0.0) or not ult(oword[W](value), upos_inf[W]()):
        raise Error("ValueError: " + where + ": " + name + " must be positive and finite, got " + String(value))
    return value


def lengths[W: DType](a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, axes: Int, where: String) raises -> List[Float64]:
    """The box's sides, one an axis of the array in its order."""
    var made = List[Float64]()
    if q[unsafe_offset=I_LENGTH_GIVEN] == 0:
        var side = positive[W](f[unsafe_offset=F_LENGTH], "length", where)
        for _ in range(axes):  # small-loop(the axes)
            made.append(side)
        return made^
    if q[unsafe_offset=I_LENGTH_COUNT] != axes:
        raise Error("ValueError: " + where + ": length has " + String(q[unsafe_offset=I_LENGTH_COUNT]) + " entries; the grid has " + String(axes)
                    + " axes")
    var src = f5_floats(a[unsafe_offset=A_LENGTH])
    for k in range(axes):  # small-loop(the axes)
        made.append(positive[W](src[unsafe_offset=k], "length", where))
    return made^


def args_read[W: DType, //](args: Given[W], lead: List[Int], where: String, mut nargs: Int) raises -> Bool:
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


struct NotAbove[W: DType](StiffWordCell):
    """a = 1 where b's number is not above s0: rows of n numbers, i0 words from one to the next."""

    comptime E = Self.W

    @staticmethod
    def run(u: Int, g: StiffArgsOf[Self.E], a: WPtr[Self.E], b: WPtr[Self.E], c: WPtr[Self.E], d: WPtr[Self.E], e: WPtr[Self.E], f: WPtr[Self.E],
            p: IPtr, q: IPtr, w: DPtr):
        var row = u // g.n
        a[unsafe_offset=u] = unum[Self.E, 0.0]() if ugt(b[unsafe_offset=row * g.i0 + u - row * g.n], g.s0) else unum[Self.E, 1.0]()


def above[DEVICE: Bool, //, W: DType](mut col: StiffColumn[DEVICE], words: Int, rows: Int, wide: Int, apart: Int, floor: Int, name: String,
                                      where: String) raises:
    """Refused where one of `rows` rows of `wide` numbers on the column, `apart` words from one to the next, is not above `floor`. Once a call, before its
    steps: a launch, a sum and its one word home."""
    var marks = col.room[W](rows * wide)
    col.word_cells[NotAbove[W]](rows * wide, 1, StiffArgsOf[W](n=wide, i0=apart, s0=oword[W](Float64(floor))), StiffWords(a=marks, b=words))
    var told = col.home[W](rows_summed[W](col, marks, 1, rows * wide), 1)
    if ugt(told[0], unum[W, 0.0]()):
        raise Error("ValueError: " + where + ": " + name + " must be above " + String(floor))


def by_member_or_one[W: DType, //](given: Given[W], lead: List[Int], name: String, where: String) raises:
    if given.count != 1 and not same_shape(given.shape, lead):
        refuse_shape(given, name, "one number, or the axes of the batch", where)


def lent_words[DEVICE: Bool, W: DType, //](mut col: StiffColumn[DEVICE], given: Given[W]) raises -> Int:
    """Where the column reads an array: where it lies, or the one upload of the host's."""
    comptime if DEVICE:
        if not given.there:
            var at = col.room[W](given.count)
            col.take[W](given.address, False, given.count, at)
            return at
    return given.address


def answer_words[DEVICE: Bool, //, W: DType](mut col: StiffColumn[DEVICE], at: Int, count: Int, there: Bool) raises -> Int:
    """Where the column writes an answer whose words are at `at`: there, or in words that `landed` brings home."""
    comptime if DEVICE:
        if not there:
            return col.room[W](count)
    return at


def landed[DEVICE: Bool, //, W: DType](mut col: StiffColumn[DEVICE], words: Int, at: Int, count: Int, there: Bool) raises:
    """The end of an answer. The caller waits after the last one."""
    comptime if DEVICE:
        if there:
            publish_words(col.ctx[0], at, count, stepper_dtype[W]())
        else:
            col.home_into[W](words, count, at)
