# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT A CALL OF mojolearn.streaming ASKS, AND ITS ANSWERS: the request's words (core/schema/functions/streaming.json), read and checked once a call,
and the fields of its RESULT. Array k has address k, its rank int k, its extents from int 8 + 8 k, its dtype word int 72 + k. Host; no state."""
from core.device_lent import LENT_INFINITE, LENT_NAN, LentAnswers, lent_home, lent_marks
from core.device_write import DEVICE_ARRAY_BIT, on_device
from core.fn_f5_shared import F5FloatPtr, F5IntPtr, f5_addr, f5_count, f5_field, f5_lent, f5_mint, f5_rank_shape, f5_shape_text, f5_singles
from core.host_finite_scan import host_all_finite_f32
from core.member_dtypes import MEMBER_F32, MEMBER_F64, member_dtype_bytes
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.result_store import ResultArray
from core.seed_none import SEED_NONE_MODEL, seed_of_none
from core.session_context import sequence_ctx

# ---- the arrays
comptime A_STATE = 0
comptime A_X = 1
comptime A_Y = 2
comptime A_W = 3
comptime A_NOMINAL = 4     # the numbers of a list: nominal_attributes' places
comptime A_N = 5
comptime A_ANSWERS = 5     # test_then_learn_values_vjp's grad_y_pred
comptime A_GRAD = 2        # grad_y_proba, grad_y_pred, grad_estimation
comptime A_GRAD_TOTAL = 3
comptime A_GRAD_VARIANCE = 6
comptime ST_ADDRESSES = 8
comptime I_EXTENTS = 8
comptime I_DTYPE = 72
# ---- the whole numbers
comptime I_KIND = 80       # a detector's DK_*, a model's TK_*
comptime I_STREAMS = 81    # -1: one stream, its answers numbers
comptime I_CLOCK = 82
comptime I_BUCKETS = 83
comptime I_LEAST = 84      # min_window_length, min_instances, warm_start
comptime I_GRACE = 85
comptime I_MODE = 86
comptime I_WINDOW = 87     # window_size, drift_window_threshold
comptime I_STAT = 88
comptime I_SEED = 89       # -1: none
comptime I_FEATURES = 90
comptime I_CLASSES = 91
comptime I_MODELS = 92
comptime I_DEPTH = 93      # -1: none
comptime I_CRITERION = 94
comptime I_PREDICTION = 95
comptime I_NB_LEAST = 96
comptime I_SPLITS = 97
comptime I_BINARY = 98
comptime I_PREPRUNE = 99
comptime I_POOR = 100
comptime I_LEAVES = 101
comptime I_NOMINAL = 102   # how many places A_NOMINAL holds
comptime I_CATEGORIES = 103
comptime I_SUBSET = 104    # max_features, a count, where I_SUBSET_WAY is 3
comptime I_UNWEIGHTED = 105
comptime I_SAMPLING = 106  # bootstrap_sampling
comptime I_ALTERNATES = 107
comptime I_LEAST_SPLIT = 108
comptime I_TELLS = 109     # 1: the answers before each row is learned, too
comptime I_VALUES = 110    # 1: the answers are numbers, a regressor's
comptime I_SUBSET_WAY = 111  # 0 every feature, 1 'sqrt', 2 'log2', 3 I_SUBSET of them
comptime I_MEDIAN = 112    # aggregation_method: 0 the mean, 1 the median
comptime I_SPEED = 113     # stream_speed
comptime ST_INTS = 114
# ---- the settings
comptime F_DELTA = 0       # delta, warning_threshold, alpha, micro_cluster_r_factor
comptime F_SECOND = 1      # drift_threshold, beta, threshold
comptime F_ALPHA = 2       # Page-Hinkley's alpha, a quantile's q, mu
comptime F_TAU = 3
comptime F_SHARE = 4
comptime F_BRANCH = 5
comptime F_SIZE = 6        # max_size, MiB
comptime F_LAMBDA = 7      # lambda_value, decaying_factor
comptime F_WARN = 8
comptime F_DRIFT = 9
comptime F_SWITCH = 10
comptime F_DECAY = 11
comptime F_RADIUS = 12     # radius, epsilon
comptime F_RATE = 13
comptime ST_FLOATS = 14

comptime _MOST = 2147483647


struct Given(ImplicitlyCopyable, Movable):
    """An array of numbers where it lies (address 0: none)."""

    var address: Int
    var wide: Bool
    var there: Bool

    def __init__(out self, address: Int = 0, wide: Bool = False, there: Bool = False):
        self.address = address
        self.wide = wide
        self.there = there


struct StreamAnswers(Movable):
    """The answers of a call: a field of the RESULT each, or device words of the call's where an array was lent there."""

    var made: LentAnswers
    var fields: List[ResultArray]

    def __init__(out self, there: Bool):
        self.made = LentAnswers(there)
        self.fields = List[ResultArray]()

    def add(mut self, name: String, shape: List[Int], dtype: Int) raises -> Given:
        """One more, and where it is written."""
        var count = f5_count(shape)
        var wide = dtype != MEMBER_F32
        if self.made.there and count > 0:
            return Given(self.made.make(name.copy(), dtype, shape, member_dtype_bytes(dtype) * count, len(self.fields)), wide, True)
        var field = f5_field(name.copy(), dtype, shape, False)
        var at = f5_addr(field) if count > 0 else 0
        self.fields.append(field^)
        return Given(at, wide, False)

    def mint(mut self, result: Int) raises:
        var own = List[ResultArray]()
        swap(own, self.fields)
        self.made.give_into(own)
        f5_mint(own^, result)


def st_shape(q: F5IntPtr, k: Int) raises -> List[Int]:
    return f5_rank_shape(q, k, I_EXTENTS + 8 * k)


def st_given(a: F5IntPtr, q: F5IntPtr, k: Int) -> Given:
    """Array k where it lies: float32, or float64 as its dtype word says on the device (on the host a record alone is float64)."""
    var there = a[unsafe_offset=k] != 0 and on_device(q[unsafe_offset=I_DTYPE + k])
    var wide = k == A_STATE
    if there:
        wide = (q[unsafe_offset=I_DTYPE + k] & ~DEVICE_ARRAY_BIT) == MEMBER_F64
    return Given(a[unsafe_offset=k], wide, there)


def st_numbers(x: Given, count: Int) raises -> List[Float64]:
    """The first `count` numbers of a record: the settings a call decides by. Of one on the device they come home, counted."""
    var numbers = List[Float64](capacity=count)
    if x.wide:
        var home = lent_home[DType.float64](x.address, count) if x.there else f5_lent[DType.float64](x.address, count)
        for k in range(count):  # small-loop(a record's settings)
            numbers.append(home[k])
        return numbers^
    var home = lent_home[DType.float32](x.address, count) if x.there else f5_lent[DType.float32](x.address, count)
    for k in range(count):  # small-loop(a record's settings)
        numbers.append(Float64(home[k]))
    return numbers^


def st_required(a: F5IntPtr, k: Int, name: String, where: String) raises:
    if a[unsafe_offset=k] == 0:
        raise Error("TypeError: " + where + ": " + name + " is required")


def st_finite(x: Given, count: Int, what: String, where: String) raises:
    """A float32 array holds finite numbers: one scan where it lies."""
    if count < 1:
        return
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


def st_count(q: F5IntPtr, field: Int, name: String, least: Int, where: String, most: Int = _MOST) raises -> Int:
    var v = q[unsafe_offset=field]
    if v < least or v > most:
        raise Error("ValueError: " + where + ": " + name + " must be from " + String(least) + " to " + String(most) + ", got " + String(v))
    return v


def st_between(f: F5FloatPtr, field: Int, name: String, least: Float64, most: Float64, open: Bool, where: String) raises -> Float64:
    """A setting from `least` to `most`; `open`: neither of them itself."""
    var v = f[unsafe_offset=field]
    var fine = (v > least and v < most) if open else (v >= least and v <= most)
    if not fine:
        var words = String(" must be above ") + String(least) + " and below " if open else String(" must be from ") + String(least) + " to "
        raise Error("ValueError: " + where + ": " + name + words + String(most) + ", got " + String(v))
    return v


def st_seed(q: F5IntPtr, where: String) raises -> Int:
    """The seed, 32 bits; None is the library's fixed one (core/seed_none.mojo)."""
    var seed = q[unsafe_offset=I_SEED]
    if seed == -1:
        return Int(seed_of_none(SEED_NONE_MODEL, where))
    if seed < 0 or seed > 4294967295:
        raise Error("ValueError: " + where + ": seed must be from 0 to 4294967295, got " + String(seed))
    return seed


struct Rows(Movable):
    """The rows X of a call: n rows of d numbers, or one row given as (d,)."""

    var n: Int
    var one: Bool

    def __init__(out self, n: Int, one: Bool):
        self.n = n
        self.one = one

    def lead(self) -> List[Int]:
        """The axes of an answer a row: none for one row."""
        var shape = List[Int]()
        if not self.one:
            shape.append(self.n)
        return shape^


def st_rows(a: F5IntPtr, q: F5IntPtr, d: Int, where: String) raises -> Rows:
    st_required(a, A_X, "X", where)
    var shape = st_shape(q, A_X)
    var rank = len(shape)
    if (rank != 1 and rank != 2) or shape[rank - 1] != d or f5_count(shape) < 1:
        raise Error("ValueError: " + where + ": X must be rows of the model's " + String(d) + " features, (n, " + String(d) + "), or one row, (" + String(d)
                    + ",), got shape " + f5_shape_text(shape))
    if f5_count(shape) > _MOST:
        raise Error("ValueError: " + where + ": X holds more than 2147483647 numbers")
    st_finite(st_given(a, q, A_X), f5_count(shape), "X", where)
    return Rows(shape[0] if rank == 2 else 1, rank == 1)


def st_beside(a: F5IntPtr, q: F5IntPtr, k: Int, name: String, rows: Rows, where: String) raises -> Given:
    """Array k, a number a row."""
    var shape = st_shape(q, k)
    if f5_count(shape) != rows.n or len(shape) > 1:
        raise Error("ValueError: " + where + ": " + name + " must hold one number a row of X, " + String(rows.n) + ", got shape " + f5_shape_text(shape))
    var x = st_given(a, q, k)
    st_finite(x, rows.n, name, where)
    return x
