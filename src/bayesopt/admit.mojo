# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT A CALL OF mojolearn.bayesopt ASKS: the request's words (core/schema/functions/bayesopt.json), read and checked once a call. Array k has
address k, its rank int k, its extents from int 16 + 8 k, its dtype word int 144 + k. Host; no state."""
from core.device_lent import LENT_INFINITE, LENT_NAN, lent_home, lent_marks
from core.device_write import DEVICE_ARRAY_BIT, on_device
from core.fn_f5_shared import F5FloatPtr, F5IntPtr, f5_count, f5_lent, f5_rank_shape, f5_shape_text, f5_singles
from core.host_finite_scan import host_all_finite_f32
from core.member_dtypes import MEMBER_F32
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.seed_none import SEED_NONE_SAMPLER, seed_of_none
from core.session_context import sequence_ctx
from bayesopt.acquire import BoHead
from bayesopt.fit import BoGiven
from bayesopt.words import (
    AH_CELLS, AH_GOALS, ACQ_MAGIC, AH_D, AH_F, AH_FB, AH_GIVEN, AH_KIND, AH_LEN, AH_M, AH_MAGIC, AH_N, AH_S, AK_COUNT, MODEL_COLS, MODEL_MAGIC, MODEL_ROWS, model_cols,
)

# ---- the arrays
comptime A_X = 0             # train_X, X
comptime A_Y = 1             # train_Y, Y
comptime A_YVAR = 2
comptime A_MODEL = 3
comptime A_ACQF = 4
comptime A_BOUNDS = 5
comptime A_PENDING = 6
comptime A_FRONT = 7         # X_baseline, X_discrete
comptime A_LIMITS = 8
comptime A_STARTS = 9        # batch_initial_conditions
comptime A_GRAD = 10         # grad_mean, grad_outputs, grad_model, grad_acq_function, grad_candidates, grad_X
comptime A_GRAD_VARIANCE = 11
comptime A_GRAD_COVARIANCE = 12
comptime A_LENGTHS = 13
comptime A_STATE = 14
comptime A_CHOICES = 15
comptime I_EXTENTS = 16
comptime I_DTYPE = 144
# ---- the whole numbers
comptime I_KERNEL = 160
comptime I_PRIOR = 161
comptime I_STANDARDIZE = 162
comptime I_NORMALIZE = 163
comptime I_MAXITER = 164
comptime I_KIND = 165
comptime I_MAXIMIZE = 166
comptime I_OBJECTIVE = 167
comptime I_SAMPLES = 168
comptime I_SEED = 169        # -1: none
comptime I_FAT = 170
comptime I_Q = 171
comptime I_RESTARTS = 172
comptime I_RAW = 173         # -1: none
comptime I_SEQUENTIAL = 174
comptime I_BEST_ONLY = 175
comptime I_NOISE = 176
comptime I_COVARIANCE = 177
comptime I_INITIAL = 178     # -1: none
comptime I_ACQUISITION = 179
comptime I_TURNS = 180
comptime I_HANDLE = 181
comptime I_UNIQUE = 182
comptime I_SCALE_GIVEN = 183
comptime I_NOISE_GIVEN = 184
comptime I_WRT = 185         # 0 in the points, 1 in the model or the acquisition function
comptime BO_FN_INTS = 186
# ---- words that mean another thing in one operation, whose own ones are taken by none of its arguments
comptime I_PRUNE = 182       # q_noisy_expected_improvement: prune_baseline
comptime I_VALUES = 177      # optimize_acqf, optimize_acqf_discrete: return_acq_values
comptime I_MOST = 164        # optimize_acqf_discrete: max_batch_size
comptime A_AVOID = 7         # optimize_acqf_discrete: X_avoid
comptime A_REF = 13          # the functions of several objectives: ref_point, scalarization_weights
comptime A_PARTS = 15        # partitioning
comptime F_ALPHA = 1         # q_nparego: alpha
comptime A_OPTIONS = 10      # optimize_acqf: the numbers of its dict, and their keys
comptime A_OPTION_KEYS = 11
comptime I_OPTION_COUNT = 96
comptime I_OPTION_BYTES = 104
# ---- the settings
comptime F_BEST = 0
comptime F_BETA = 1
comptime F_ETA = 2
comptime F_TAU_MAX = 3
comptime F_TAU_RELU = 4
comptime F_SCALE = 5
comptime F_NOISE = 6
comptime BO_FN_FLOATS = 7
comptime BO_FN_ADDRESSES = 16

comptime _MOST = 2147483647


def bo_shape(q: F5IntPtr, k: Int) raises -> List[Int]:
    return f5_rank_shape(q, k, I_EXTENTS + 8 * k)


def bo_there(a: F5IntPtr, q: F5IntPtr, k: Int) -> Bool:
    return a[unsafe_offset=k] != 0 and on_device(q[unsafe_offset=I_DTYPE + k])


def bo_singles_of(a: F5IntPtr, q: F5IntPtr, k: Int) -> BoGiven:
    """Array k, a float32 one, where it lies."""
    return BoGiven(a[unsafe_offset=k], False, bo_there(a, q, k))


def bo_doubles_of(a: F5IntPtr, q: F5IntPtr, k: Int) -> BoGiven:
    """Array k, a float64 one: on the host always, on the device its own width."""
    var there = bo_there(a, q, k)
    var narrow = there and (q[unsafe_offset=I_DTYPE + k] & ~DEVICE_ARRAY_BIT) == MEMBER_F32
    return BoGiven(a[unsafe_offset=k], not narrow, there)


def bo_numbers(x: BoGiven, count: Int) raises -> List[Float64]:
    """The first `count` numbers of an array: the settings a call decides by. One that lies on the device comes home, counted (`lent_home`)."""
    var numbers = List[Float64](capacity=count)
    if x.wide:
        var home = lent_home[DType.float64](x.address, count) if x.there else f5_lent[DType.float64](x.address, count)
        for k in range(count):  # small-loop(a setting's numbers)
            numbers.append(home[k])
        return numbers^
    var home = lent_home[DType.float32](x.address, count) if x.there else f5_lent[DType.float32](x.address, count)
    for k in range(count):  # small-loop(a setting's numbers)
        numbers.append(Float64(home[k]))
    return numbers^


def bo_required(a: F5IntPtr, k: Int, name: String, where: String) raises:
    if a[unsafe_offset=k] == 0:
        raise Error("TypeError: " + where + ": " + name + " is required")


def bo_finite(x: BoGiven, count: Int, what: String, where: String) raises:
    """A float32 array holds finite numbers: one scan where it lies."""
    var fine: Bool
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        fine = host_all_finite_f32(f5_singles(x.address), count)
    else:
        if x.there:
            fine = (lent_marks(sequence_ctx(), x.address, count) & (LENT_NAN | LENT_INFINITE)) == 0
        else:
            fine = host_all_finite_f32(f5_singles(x.address), count)
    if not fine:
        raise Error("ValueError: " + where + ": " + what + " must hold finite numbers")


struct BoModelShape(ImplicitlyCopyable, Movable):
    var m: Int
    var n: Int
    var d: Int

    def __init__(out self, m: Int, n: Int, d: Int):
        self.m = m
        self.n = n
        self.d = d


def bo_model_shape(a: F5IntPtr, q: F5IntPtr, where: String) raises -> BoModelShape:
    """The sizes of the model, by its array's shape; of one on the host its first number too."""
    var refusal = String("TypeError: ") + where + ": model must be a bayesopt.SingleTaskGP, or the float64 array one holds"
    bo_required(a, A_MODEL, "model", where)
    var shape = bo_shape(q, A_MODEL)
    if len(shape) != 3:
        raise Error(refusal)
    var n = shape[1] - MODEL_ROWS
    var d = shape[2] - n - MODEL_COLS
    if shape[0] < 1 or n < 1 or d < 1:
        raise Error(refusal)
    var x = bo_doubles_of(a, q, A_MODEL)
    if not x.there:
        var magic = bo_numbers(x.past(n * model_cols(n, d) + d), 1)
        if magic[0] != Float64(MODEL_MAGIC):
            raise Error(refusal)
    return BoModelShape(shape[0], n, d)


def bo_head_of(a: F5IntPtr, q: F5IntPtr, where: String) raises -> BoHead:
    """The head of the acquisition function given: AH_LEN numbers, which come home from an array on the device (the sizes its words are laid out
    by)."""
    var refusal = String("TypeError: ") + where + ": acq_function must be an acquisition function of mojolearn.bayesopt, or the float64 array one holds"
    bo_required(a, A_ACQF, "acq_function", where)
    var count = f5_count(bo_shape(q, A_ACQF))
    if count < AH_LEN:
        raise Error(refusal)
    var x = bo_doubles_of(a, q, A_ACQF)
    var numbers = bo_numbers(x, AH_LEN)
    var fine = numbers[AH_MAGIC] == Float64(ACQ_MAGIC) and numbers[AH_KIND] >= 0.0 and numbers[AH_KIND] < Float64(AK_COUNT)
    var fields: List[Int] = [AH_M, AH_N, AH_D, AH_F, AH_FB, AH_S, AH_GIVEN, AH_CELLS, AH_GOALS]
    for k in range(len(fields)):  # small-loop(the sizes)
        fine = fine and numbers[fields[k]] >= (1.0 if k < 3 else 0.0) and numbers[fields[k]] <= Float64(_MOST)
    if not fine or numbers[AH_GIVEN] < numbers[AH_F]:
        raise Error(refusal)
    var head = BoHead(Int(numbers[AH_KIND]), Int(numbers[AH_M]), Int(numbers[AH_N]), Int(numbers[AH_D]))
    head.numbers = numbers^
    if head.words() != count:
        raise Error(refusal)
    head.limits = bo_numbers(x.past(AH_LEN), 2 * head.whole(AH_M))  # (a function with one point more pending is made with them)
    return head^


struct BoBatches(Movable):
    """The points X: batches of q points, and the shape of the batches."""

    var b: Int
    var q: Int
    var lead: List[Int]

    def __init__(out self, b: Int, q: Int, var lead: List[Int]):
        self.b = b
        self.q = q
        self.lead = lead^


def bo_batches(a: F5IntPtr, q: F5IntPtr, k: Int, name: String, d: Int, where: String) raises -> BoBatches:
    """Array k as (..., q, d) points of a model of d variables."""
    bo_required(a, k, name, where)
    var shape = bo_shape(q, k)
    var rank = len(shape)
    if rank < 2 or shape[rank - 1] != d or f5_count(shape) < 1:
        raise Error("ValueError: " + where + ": " + name + " must hold points of " + String(d) + " variables along its last axis and q of them along the "
                    + "one before, (..., q, " + String(d) + "), got shape " + f5_shape_text(shape))
    if f5_count(shape) > _MOST:
        raise Error("ValueError: " + where + ": " + name + " holds more than 2147483647 numbers")
    var lead = List[Int]()
    var b = 1
    for e in range(rank - 2):  # small-loop(the batches' axes)
        lead.append(shape[e])
        b *= shape[e]
    bo_finite(bo_singles_of(a, q, k), f5_count(shape), name, where)
    return BoBatches(b, shape[rank - 2], lead^)


def bo_rows(a: F5IntPtr, q: F5IntPtr, k: Int, name: String, d: Int, where: String) raises -> Int:
    """Array k as (count, d) points; 0 where it is not given."""
    if a[unsafe_offset=k] == 0:
        return 0
    var shape = bo_shape(q, k)
    if len(shape) != 2 or shape[1] != d:
        raise Error("ValueError: " + where + ": " + name + " must be points of " + String(d) + " variables, (count, " + String(d) + "), got shape "
                    + f5_shape_text(shape))
    if shape[0] > 0:
        bo_finite(bo_singles_of(a, q, k), shape[0] * d, name, where)
    return shape[0]


def bo_bounds(a: F5IntPtr, q: F5IntPtr, d: Int, where: String) raises -> List[Float64]:
    """bounds, (2, d): the lower corner, then the upper one. d 0: any count."""
    bo_required(a, A_BOUNDS, "bounds", where)
    var shape = bo_shape(q, A_BOUNDS)
    if len(shape) != 2 or shape[0] != 2 or shape[1] < 1 or (d > 0 and shape[1] != d):
        raise Error("ValueError: " + where + ": bounds must be the lower and the upper bound of each variable, (2, " + (String(d) if d > 0 else String("d"))
                    + "), got shape " + f5_shape_text(shape))
    var numbers = bo_numbers(bo_doubles_of(a, q, A_BOUNDS), 2 * shape[1])
    for j in range(shape[1]):  # small-loop(the variables)
        var width = numbers[shape[1] + j] - numbers[j]
        if not (width > 0.0) or width - width != 0.0:
            raise Error("ValueError: " + where + ": variable " + String(j) + " has the bounds " + String(numbers[j]) + " and "
                        + String(numbers[shape[1] + j]) + "; they must be finite, the upper one above the lower one")
    return numbers^


def bo_limits(a: F5IntPtr, q: F5IntPtr, m: Int, first: Int, name: String, where: String) raises -> List[Float64]:
    """The outcomes' bounds, two an outcome, NaN where there is none. Array A_LIMITS holds rows for the outcomes from `first` on, a lower and an upper
    one each; an infinite one is none."""
    var none = Float64(0) / Float64(0)
    var limits = List[Float64](length=2 * m, fill=none)
    if a[unsafe_offset=A_LIMITS] == 0:
        return limits^
    var shape = bo_shape(q, A_LIMITS)
    if len(shape) != 2 or shape[0] != m - first or shape[1] != 2:
        raise Error("ValueError: " + where + ": " + name + " must hold a lower and an upper bound for each of " + String(m - first)
                    + " outcomes, (" + String(m - first) + ", 2), infinite where there is none, got shape " + f5_shape_text(shape))
    var numbers = bo_numbers(bo_doubles_of(a, q, A_LIMITS), 2 * (m - first))
    for o in range(m - first):  # small-loop(the outcomes)
        var low = numbers[2 * o]
        var high = numbers[2 * o + 1]
        if low - low == 0.0:
            limits[2 * (first + o)] = low
        if high - high == 0.0:
            limits[2 * (first + o) + 1] = high
        if low >= high:
            raise Error("ValueError: " + where + ": " + name + " bounds an outcome by " + String(low) + " and " + String(high)
                        + "; the upper one must be above the lower one")
    return limits^


def bo_limited(limits: List[Float64]) -> Bool:
    for k in range(len(limits)):  # small-loop(two an outcome)
        if limits[k] == limits[k]:
            return True
    return False


def bo_seed(q: F5IntPtr, where: String) raises -> UInt64:
    """The seed, 32 bits; None is the library's fixed one (core/seed_none.mojo)."""
    var seed = q[unsafe_offset=I_SEED]
    if seed == -1:
        return seed_of_none(SEED_NONE_SAMPLER, where)
    if seed < 0 or seed > 4294967295:
        raise Error("ValueError: " + where + ": seed must be from 0 to 4294967295, got " + String(seed))
    return UInt64(seed)


def bo_count(q: F5IntPtr, field: Int, name: String, least: Int, most: Int, where: String) raises -> Int:
    var v = q[unsafe_offset=field]
    if v < least or v > most:
        raise Error("ValueError: " + where + ": " + name + " must be from " + String(least) + " to " + String(most) + ", got " + String(v))
    return v
