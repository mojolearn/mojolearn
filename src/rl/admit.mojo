# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT A CALL OF mojolearn.rl ASKS AND WHERE ITS ARRAYS LIE: the request's words (core/schema/functions/rl.json), read and checked once a call. Array k
has address k, its rank int k, its extents from int 15 + 8 k, its dtype word int 135 + k.

STATES AND NUMBERED ACTIONS are int32 outside and 64-bit whole numbers in the column (never a float): `RlIds` widens them where the column runs, or
narrows an answer's, in one launch on the session's queue; on the host across its cores. No state."""
from core.device_lent import LENT_INFINITE, LENT_NAN, LentAnswers, answer_land, answer_words, lent_home, lent_marks, lent_words
from core.device_write import DEVICE_ARRAY_BIT, on_device
from core.fn_f5_shared import (
    F5FloatPtr, F5IntPtr, f5_addr, f5_count, f5_field, f5_lent, f5_mint, f5_rank_shape, f5_shape_text, f5_singles, f5_words32,
)
from core.host_column import host_items
from core.host_finite_scan import host_all_finite_f32
from core.launch_words import launch_tid
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.result_store import ResultArray
from core.seed_none import SEED_NONE_SAMPLER, seed_of_none
from core.session_context import sequence_ctx
from max.gpu.host import DeviceBuffer
from optimize.word_column import IntegerP, WORD_TPB, WordColumn, WordP, word_grid

# ---- the arrays (what each operation calls them: rl/rl_fn_entry.mojo)
comptime A_STATE = 0         # float64: an agent, a table
comptime A_ENV = 1           # float64: an environment; read on the host
comptime A_X0 = 2            # float32
comptime A_X1 = 3
comptime A_X2 = 4
comptime A_X3 = 5
comptime A_X4 = 6
comptime A_X5 = 7
comptime A_GRAD = 8
comptime A_GRAD2 = 9
comptime A_I0 = 10           # int32
comptime A_I1 = 11
comptime A_I2 = 12
comptime A_I3 = 13
comptime A_WIDTHS = 14       # int32, read on the host
comptime RL_FN_ADDRESSES = 15
comptime I_EXTENTS = 15
comptime I_DTYPE = 135
# ---- the whole numbers
comptime I_KIND = 150
comptime I_NS = 151
comptime I_NA = 152          # 0: none
comptime I_N = 153
comptime I_SEED = 154        # -1: none
comptime I_STEPS = 155
comptime I_LIMIT = 156       # 0: none
comptime I_HANDLES = 157     # the programs' of a step, a reset and an observation
comptime I_MAXITER = 160
comptime I_NSTEPS = 161
comptime I_BATCH = 162
comptime I_NEPOCHS = 163
comptime I_CAP = 164
comptime I_START = 165
comptime I_FREQ = 166
comptime I_GRADS = 167
comptime I_TARGET = 168
comptime I_DELAY = 169
comptime I_DOUBLE = 170
comptime I_DUEL = 171
comptime I_NORMAL = 172
comptime I_ACT = 173
comptime I_OPT = 174
comptime I_FLAG = 175        # deterministic
comptime I_ENT_AUTO = 176
comptime I_TENT_GIVEN = 177
comptime I_FIRST = 178
comptime I_WRT = 179
comptime RL_FN_INTS = 180
# ---- the numbers
comptime N_GAMMA = 0
comptime N_LAMBDA = 1
comptime N_TOL = 2
comptime N_CLIP = 3
comptime N_TAU = 4
comptime N_LR = 5
comptime N_EPS0 = 6
comptime N_EPS1 = 7
comptime N_FRACTION = 8
comptime N_ENT = 9
comptime N_VF = 10
comptime N_MAXNORM = 11      # 0: none
comptime N_SIGMA = 12
comptime N_TSIGMA = 13
comptime N_TCLIP = 14
comptime N_TENT = 15
comptime RL_FN_FLOATS = 16

comptime RL_MOST = 2147483647


struct RlGiven(ImplicitlyCopyable, Movable):
    """An array of numbers where it lies (address 0: none)."""

    var address: Int
    var wide: Bool
    var there: Bool

    def __init__(out self, address: Int = 0, wide: Bool = False, there: Bool = False):
        self.address = address
        self.wide = wide
        self.there = there


def rl_one(count: Int) -> List[Int]:
    """The shape (count,)."""
    return List[Int](length=1, fill=count)


def rl_shape(q: F5IntPtr, k: Int) raises -> List[Int]:
    return f5_rank_shape(q, k, I_EXTENTS + 8 * k)


def rl_same(a: List[Int], b: List[Int]) -> Bool:
    if len(a) != len(b):
        return False
    for k in range(len(a)):  # small-loop(the axes)
        if a[k] != b[k]:
            return False
    return True


def rl_given(a: F5IntPtr, q: F5IntPtr, k: Int) -> RlGiven:
    """Array k where it lies: a record is float64 (float32 where a session holds it so), the others 32-bit."""
    var there = a[unsafe_offset=k] != 0 and on_device(q[unsafe_offset=I_DTYPE + k])
    var wide = (k == A_STATE or k == A_ENV) and not (there and (q[unsafe_offset=I_DTYPE + k] & ~DEVICE_ARRAY_BIT) == MEMBER_F32)
    return RlGiven(a[unsafe_offset=k], wide, there)


def rl_any_there(a: F5IntPtr, q: F5IntPtr) -> Bool:
    """Whether the call was lent an array on the device: its answers then stay there."""
    for k in range(RL_FN_ADDRESSES):  # small-loop(the request's arrays)
        if a[unsafe_offset=k] != 0 and on_device(q[unsafe_offset=I_DTYPE + k]):
            return True
    return False


def rl_numbers(x: RlGiven, first: Int, count: Int) raises -> List[Float64]:
    """`count` numbers of a record from number `first` on, on the host: what the launches are laid out by. One that lies on the device brings them home,
    counted."""
    var numbers = List[Float64](capacity=count)
    if x.wide:
        var home = lent_home[DType.float64](x.address + 8 * first, count) if x.there else f5_lent[DType.float64](x.address + 8 * first, count)
        for k in range(count):  # small-loop(the settings)
            numbers.append(home[k])
        return numbers^
    var home = lent_home[DType.float32](x.address + 4 * first, count) if x.there else f5_lent[DType.float32](x.address + 4 * first, count)
    for k in range(count):  # small-loop(the settings)
        numbers.append(Float64(home[k]))
    return numbers^


def rl_required(a: F5IntPtr, k: Int, name: String, where: String) raises:
    if a[unsafe_offset=k] == 0:
        raise Error("TypeError: " + where + ": " + name + " is required")


def rl_finite(x: RlGiven, count: Int) raises -> Bool:
    """Whether `count` float32 numbers are finite: one scan where they lie."""
    if count < 1:
        return True
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return host_all_finite_f32(f5_singles(x.address), count)
    else:
        if x.there:
            return (lent_marks(sequence_ctx(), x.address, count) & (LENT_NAN | LENT_INFINITE)) == 0
        return host_all_finite_f32(f5_singles(x.address), count)


def rl_floats(a: F5IntPtr, q: F5IntPtr, k: Int, name: String, wanted: List[Int], where: String) raises -> RlGiven:
    """Array k, float32 numbers of the shape `wanted`, all finite."""
    rl_required(a, k, name, where)
    var shape = rl_shape(q, k)
    if not rl_same(shape, wanted):
        raise Error("ValueError: " + where + ": " + name + " must have the shape " + f5_shape_text(wanted) + ", got " + f5_shape_text(shape))
    var x = rl_given(a, q, k)
    if not rl_finite(x, f5_count(wanted)):
        raise Error("ValueError: " + where + ": " + name + " must hold finite numbers")
    return x


def rl_maybe(a: F5IntPtr, q: F5IntPtr, k: Int, name: String, wanted: List[Int], where: String) raises -> RlGiven:
    """`rl_floats` of an array that may be left out."""
    if a[unsafe_offset=k] == 0:
        return RlGiven()
    return rl_floats(a, q, k, name, wanted, where)


def rl_whole(a: F5IntPtr, q: F5IntPtr, k: Int, name: String, wanted: List[Int], where: String) raises -> RlGiven:
    """Array k, int32 numbers of the shape `wanted`; their range is counted where the column runs."""
    rl_required(a, k, name, where)
    var shape = rl_shape(q, k)
    if not rl_same(shape, wanted):
        raise Error("ValueError: " + where + ": " + name + " must have the shape " + f5_shape_text(wanted) + ", got " + f5_shape_text(shape))
    return rl_given(a, q, k)


def rl_count(q: F5IntPtr, field: Int, name: String, least: Int, most: Int, where: String) raises -> Int:
    var v = q[unsafe_offset=field]
    if v < least or v > most:
        raise Error("ValueError: " + where + ": " + name + " must be from " + String(least) + " to " + String(most) + ", got " + String(v))
    return v


def rl_number(f: F5FloatPtr, place: Int, name: String, least: Float64, most: Float64, open: Bool, where: String) raises -> Float64:
    """A number from `least` to `most` (infinity: no bound), above it where `open`."""
    var v = f[unsafe_offset=place]
    var fine = v - v == 0.0 and v >= least and v <= most and not (open and v == least)
    if not fine:
        var told = String(" above ") if open else String(" of at least ")
        raise Error("ValueError: " + where + ": " + name + " must be a finite number" + told + String(least)
                    + (" and at most " + String(most) if most - most == 0.0 else String("")) + ", got " + String(v))
    return v


def rl_seed(q: F5IntPtr, where: String) raises -> UInt64:
    """The seed, 32 bits; None is the library's fixed one (core/seed_none.mojo)."""
    var seed = q[unsafe_offset=I_SEED]
    if seed == -1:
        return seed_of_none(SEED_NONE_SAMPLER, where)
    if seed < 0 or seed > 4294967295:
        raise Error("ValueError: " + where + ": seed must be from 0 to 4294967295, got " + String(seed))
    return UInt64(seed)


# ---------------------------------------------------------------- whole numbers between an array and a column


def rl_widen_kernel(src: IntegerP, dst: WordP, count: Int64):
    var t = launch_tid()
    if t < Int(count):
        dst[unsafe_offset=t] = UInt64(Int(src[unsafe_offset=t]))


def rl_narrow_kernel(src: WordP, dst: IntegerP, count: Int64):
    var t = launch_tid()
    if t < Int(count):
        dst[unsafe_offset=t] = Int32(Int(src[unsafe_offset=t]))


struct RlIds(Movable):
    """States and actions between int32 arrays and a column's words. It holds what the queued copies and launches read: its owner names it after the
    column's next wait."""

    var hosts: List[List[UInt64]]
    var words: List[DeviceBuffer[DType.uint64]]
    var integers: List[DeviceBuffer[DType.int32]]

    def __init__(out self):
        self.hosts = List[List[UInt64]]()
        self.words = List[DeviceBuffer[DType.uint64]]()
        self.integers = List[DeviceBuffer[DType.int32]]()

    def load[C: WordColumn](mut self, mut c: C, at: Int, x: RlGiven, count: Int) raises:
        """The `count` whole numbers of x as words from `at` on."""
        if count < 1 or x.address == 0:
            return
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            var made = List[UInt64](length=count, fill=UInt64(0))
            var to = made.unsafe_ptr()
            var src = f5_words32(x.address)

            def one(i: Int) {imm to, imm src}:
                to[unsafe_offset=i] = UInt64(Int(src[unsafe_offset=i]))

            host_items(one, count, count)
            c.load(at, Int(made.unsafe_ptr()), count, True, False)
            self.hosts.append(made^)
        else:
            var ctx = sequence_ctx()
            var src = lent_words[DType.int32](ctx, x.address, count, x.there)
            var made = ctx.enqueue_create_buffer[DType.uint64](count)
            ctx.enqueue_function[rl_widen_kernel](src.unsafe_ptr(), made.unsafe_ptr(), Int64(count), grid_dim=(word_grid(count), 1, 1),
                                                  block_dim=(WORD_TPB, 1, 1))
            c.load(at, Int(made.unsafe_ptr()), count, True, True)
            self.integers.append(src^)
            self.words.append(made^)

    def give[C: WordColumn](mut self, mut c: C, at: Int, count: Int, to: RlGiven) raises:
        """The `count` whole numbers from word `at` on into the int32 answer `to`; the column's `finish` ends it."""
        if count < 1 or to.address == 0:
            return
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            var made = List[UInt64](length=count, fill=UInt64(0))
            c.give(at, count, Int(made.unsafe_ptr()), True, False)
            var src = made.unsafe_ptr()
            var dst = f5_words32(to.address)

            def one(i: Int) {imm src, imm dst}:
                dst[unsafe_offset=i] = Int32(Int(src[unsafe_offset=i]))

            host_items(one, count, count)
            self.hosts.append(made^)
        else:
            var ctx = sequence_ctx()
            var src = ctx.enqueue_create_buffer[DType.uint64](count)
            c.give(at, count, Int(src.unsafe_ptr()), True, True)
            var dst = answer_words[DType.int32](ctx, to.address, count, to.there)
            ctx.enqueue_function[rl_narrow_kernel](src.unsafe_ptr(), dst.unsafe_ptr(), Int64(count), grid_dim=(word_grid(count), 1, 1),
                                                   block_dim=(WORD_TPB, 1, 1))
            answer_land[DType.int32](ctx, dst, to.address, count, to.there, MEMBER_I32)
            self.words.append(src^)
            self.integers.append(dst^)

    def held(self) -> Int:
        """How much it holds: what its owner names after the wait."""
        return len(self.hosts) + len(self.words) + len(self.integers)


# ---------------------------------------------------------------- the answers


struct RlAnswers(Movable):
    """The answers of a call: a field of the RESULT each, or device words of the call's."""

    var made: LentAnswers
    var fields: List[ResultArray]

    def __init__(out self, there: Bool):
        self.made = LentAnswers(there)
        self.fields = List[ResultArray]()

    def add(mut self, name: String, shape: List[Int], dtype: Int = MEMBER_F32) raises -> RlGiven:
        """One more, and where it is written."""
        var wide = dtype == MEMBER_F64
        var count = f5_count(shape)
        if self.made.there and count > 0:
            return RlGiven(self.made.make(name.copy(), dtype, shape, (8 if wide else 4) * count, len(self.fields)), wide, True)
        var field = f5_field(name.copy(), dtype, shape, False)
        var at = f5_addr(field)
        self.fields.append(field^)
        return RlGiven(at, wide, False)

    def put(mut self, var field: ResultArray):
        """A field the host has."""
        self.fields.append(field^)

    def mint(mut self, result: Int) raises:
        var own = List[ResultArray]()
        swap(own, self.fields)
        self.made.give_into(own)
        f5_mint(own^, result)
