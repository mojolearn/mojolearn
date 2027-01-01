# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT A CALL OF mojolearn.bandits ASKS AND WHERE ITS ARRAYS LIE: the request's words (core/schema/functions/bandits.json), read and checked once a
call. Array k has address k, its rank int k, its extents from int 10 + 8 k, its dtype word int 90 + k.

ARMS ARE int32 OUTSIDE AND 64-BIT WHOLE NUMBERS IN THE COLUMN (never a float): `BdIds` widens them where the column runs, or narrows an answer's, in
one launch on the session's queue; on the host across its cores. No state."""
from core.device_lent import LENT_INFINITE, LENT_NAN, LentAnswers, answer_land, answer_words, lent_home, lent_marks, lent_words
from core.device_write import DEVICE_ARRAY_BIT, on_device
from core.fn_f5_shared import (
    F5IntPtr, f5_addr, f5_count, f5_field, f5_lent, f5_mint, f5_rank_shape, f5_shape_text, f5_singles, f5_words32,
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

# ---- the arrays
comptime A_STATE = 0
comptime A_ARMS = 1
comptime A_REWARDS = 2
comptime A_X = 3             # contexts
comptime A_Z = 4             # arm_features
comptime A_ADVICE = 5
comptime A_CHANCES = 6       # propensities, pscore
comptime A_TABLE = 7         # action_dist, expected_rewards
comptime A_AFTER = 7         # new_state (observe_vjp, which takes no table)
comptime A_MODEL = 8         # estimated_rewards
comptime A_GRAD = 9
comptime BD_FN_ADDRESSES = 10
comptime I_EXTENTS = 10
comptime I_DTYPE = 90
# ---- the whole numbers
comptime I_KIND = 100
comptime I_VARIANT = 101     # which of a kind's forms: added to it
comptime I_K = 102
comptime I_D = 103
comptime I_S = 104
comptime I_EXPERTS = 105
comptime I_SEED = 106        # -1: none
comptime I_ROUNDS = 107      # -1: none
comptime I_PENDING = 108
comptime I_MAXITER = 109
comptime I_BASELINE = 110
comptime I_ESTIMATOR = 111
comptime I_WRT = 112         # arm_scores_vjp: 0 contexts, 1 arm_features, 2 state; observe_vjp: words.mojo WRT_*; the probabilities': 0 state, 1 advice
comptime I_POLICY = 113      # choose_arms: 0 epsilon-greedy, 1 softmax
comptime I_ETA_GIVEN = 114
comptime I_CLIP_GIVEN = 115
comptime BD_FN_INTS = 116
# ---- the numbers
comptime N_FIRST = 0         # epsilon, alpha, gamma, tau, prior_a, prior_mean
comptime N_SECOND = 1        # l2_lambda, eta, prior_b, prior_variance
comptime N_THIRD = 2         # decay, noise_variance
comptime N_CLIP = 3
comptime BD_FN_FLOATS = 4

comptime BD_MOST = 2147483647


struct BdGiven(ImplicitlyCopyable, Movable):
    """An array of numbers where it lies (address 0: none)."""

    var address: Int
    var wide: Bool
    var there: Bool

    def __init__(out self, address: Int = 0, wide: Bool = False, there: Bool = False):
        self.address = address
        self.wide = wide
        self.there = there


def bd_shape(q: F5IntPtr, k: Int) raises -> List[Int]:
    return f5_rank_shape(q, k, I_EXTENTS + 8 * k)


def bd_given(a: F5IntPtr, q: F5IntPtr, k: Int) -> BdGiven:
    """Array k where it lies: the record is float64 (float32 where a session holds it so), the others 32-bit."""
    var there = a[unsafe_offset=k] != 0 and on_device(q[unsafe_offset=I_DTYPE + k])
    var wide = k == A_STATE and not (there and (q[unsafe_offset=I_DTYPE + k] & ~DEVICE_ARRAY_BIT) == MEMBER_F32)
    return BdGiven(a[unsafe_offset=k], wide, there)


def bd_after(a: F5IntPtr, q: F5IntPtr) -> BdGiven:
    """The record observe answered, where its gradient is asked: float64, or float32 where a session holds it so, as A_STATE."""
    var x = bd_given(a, q, A_AFTER)
    x.wide = not (x.there and (q[unsafe_offset=I_DTYPE + A_AFTER] & ~DEVICE_ARRAY_BIT) == MEMBER_F32)
    return x


def bd_any_there(a: F5IntPtr, q: F5IntPtr) -> Bool:
    """Whether the call was lent an array on the device: its answers then stay there."""
    for k in range(BD_FN_ADDRESSES):  # small-loop(the request's arrays)
        if a[unsafe_offset=k] != 0 and on_device(q[unsafe_offset=I_DTYPE + k]):
            return True
    return False


def bd_numbers(x: BdGiven, count: Int) raises -> List[Float64]:
    """The first `count` numbers of the record: what the launches are laid out by. One that lies on the device brings them home, counted."""
    var numbers = List[Float64](capacity=count)
    if x.wide:
        var home = lent_home[DType.float64](x.address, count) if x.there else f5_lent[DType.float64](x.address, count)
        for k in range(count):  # small-loop(the settings)
            numbers.append(home[k])
        return numbers^
    var home = lent_home[DType.float32](x.address, count) if x.there else f5_lent[DType.float32](x.address, count)
    for k in range(count):  # small-loop(the settings)
        numbers.append(Float64(home[k]))
    return numbers^


def bd_required(a: F5IntPtr, k: Int, name: String, where: String) raises:
    if a[unsafe_offset=k] == 0:
        raise Error("TypeError: " + where + ": " + name + " is required")


def bd_floats(a: F5IntPtr, q: F5IntPtr, k: Int, name: String, wanted: List[Int], where: String) raises -> BdGiven:
    """Array k, float32 numbers of the shape `wanted`, all finite: one scan where it lies."""
    bd_required(a, k, name, where)
    if f5_shape_text(bd_shape(q, k)) != f5_shape_text(wanted):
        raise Error("ValueError: " + where + ": " + name + " must have the shape " + f5_shape_text(wanted) + ", got " + f5_shape_text(bd_shape(q, k)))
    var x = bd_given(a, q, k)
    var count = f5_count(wanted)
    var fine: Bool
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        fine = host_all_finite_f32(f5_singles(x.address), count)
    else:
        if x.there and count > 0:
            fine = (lent_marks(sequence_ctx(), x.address, count) & (LENT_NAN | LENT_INFINITE)) == 0
        else:
            fine = host_all_finite_f32(f5_singles(x.address), count)
    if not fine:
        raise Error("ValueError: " + where + ": " + name + " must hold finite numbers")
    return x


def bd_count(q: F5IntPtr, field: Int, name: String, least: Int, most: Int, where: String) raises -> Int:
    var v = q[unsafe_offset=field]
    if v < least or v > most:
        raise Error("ValueError: " + where + ": " + name + " must be from " + String(least) + " to " + String(most) + ", got " + String(v))
    return v


def bd_seed(q: F5IntPtr, where: String) raises -> UInt64:
    """The seed, 32 bits; None is the library's fixed one (core/seed_none.mojo)."""
    var seed = q[unsafe_offset=I_SEED]
    if seed == -1:
        return seed_of_none(SEED_NONE_SAMPLER, where)
    if seed < 0 or seed > 4294967295:
        raise Error("ValueError: " + where + ": seed must be from 0 to 4294967295, got " + String(seed))
    return UInt64(seed)


# ---------------------------------------------------------------- the arms' numbers


def bd_widen_kernel(src: IntegerP, dst: WordP, count: Int64):
    var t = launch_tid()
    if t < Int(count):
        dst[unsafe_offset=t] = UInt64(Int(src[unsafe_offset=t]))


def bd_narrow_kernel(src: WordP, dst: IntegerP, count: Int64):
    var t = launch_tid()
    if t < Int(count):
        dst[unsafe_offset=t] = Int32(Int(src[unsafe_offset=t]))


struct BdIds(Movable):
    """Arms between int32 arrays and a column's words. It holds what the queued copies and launches read: its owner names it after the column's next
    wait."""

    var host: List[UInt64]
    var words: List[DeviceBuffer[DType.uint64]]
    var integers: List[DeviceBuffer[DType.int32]]

    def __init__(out self):
        self.host = List[UInt64]()
        self.words = List[DeviceBuffer[DType.uint64]]()
        self.integers = List[DeviceBuffer[DType.int32]]()

    def load[C: WordColumn](mut self, mut c: C, at: Int, x: BdGiven, count: Int) raises:
        """The `count` arms of x as words from `at` on."""
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            self.host = List[UInt64](length=max(count, 1), fill=UInt64(0))
            var to = self.host.unsafe_ptr()
            var src = f5_words32(x.address)

            def one(i: Int) {imm to, imm src}:
                to[unsafe_offset=i] = UInt64(Int(src[unsafe_offset=i]))

            host_items(one, count, count)
            c.load(at, Int(self.host.unsafe_ptr()), count, True, False)
        else:
            var ctx = sequence_ctx()
            var src = lent_words[DType.int32](ctx, x.address, count, x.there)
            var made = ctx.enqueue_create_buffer[DType.uint64](max(count, 1))
            ctx.enqueue_function[bd_widen_kernel](src.unsafe_ptr(), made.unsafe_ptr(), Int64(count), grid_dim=(word_grid(count), 1, 1),
                                                  block_dim=(WORD_TPB, 1, 1))
            c.load(at, Int(made.unsafe_ptr()), count, True, True)
            self.integers.append(src^)
            self.words.append(made^)

    def give[C: WordColumn](mut self, mut c: C, at: Int, count: Int, to: BdGiven) raises:
        """The `count` arms from word `at` on into the int32 answer `to`; the column's `finish` ends it."""
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            self.host = List[UInt64](length=max(count, 1), fill=UInt64(0))
            c.give(at, count, Int(self.host.unsafe_ptr()), True, False)
            var src = self.host.unsafe_ptr()
            var dst = f5_words32(to.address)

            def one(i: Int) {imm src, imm dst}:
                dst[unsafe_offset=i] = Int32(Int(src[unsafe_offset=i]))

            host_items(one, count, count)
        else:
            var ctx = sequence_ctx()
            var src = ctx.enqueue_create_buffer[DType.uint64](max(count, 1))
            c.give(at, count, Int(src.unsafe_ptr()), True, True)
            var dst = answer_words[DType.int32](ctx, to.address, count, to.there)
            ctx.enqueue_function[bd_narrow_kernel](src.unsafe_ptr(), dst.unsafe_ptr(), Int64(count), grid_dim=(word_grid(count), 1, 1),
                                                   block_dim=(WORD_TPB, 1, 1))
            answer_land[DType.int32](ctx, dst, to.address, count, to.there, MEMBER_I32)
            self.words.append(src^)
            self.integers.append(dst^)

    def held(self) -> Int:
        """How much it holds: what its owner names after the wait."""
        return len(self.host) + len(self.words) + len(self.integers)


# ---------------------------------------------------------------- the answers


struct BdAnswers(Movable):
    """The answers of a call: a field of the RESULT each, or device words of the call's."""

    var made: LentAnswers
    var fields: List[ResultArray]

    def __init__(out self, there: Bool):
        self.made = LentAnswers(there)
        self.fields = List[ResultArray]()

    def add(mut self, name: String, shape: List[Int], dtype: Int = MEMBER_F32) raises -> BdGiven:
        """One more, and where it is written."""
        var wide = dtype == MEMBER_F64
        var count = f5_count(shape)
        if self.made.there and count > 0:
            return BdGiven(self.made.make(name.copy(), dtype, shape, (8 if wide else 4) * count, len(self.fields)), wide, True)
        var field = f5_field(name, dtype, shape, False)
        var at = f5_addr(field)
        self.fields.append(field^)
        return BdGiven(at, wide, False)

    def mint(mut self, result: Int) raises:
        var own = List[ResultArray]()
        swap(own, self.fields)
        self.made.give_into(own)
        f5_mint(own^, result)
