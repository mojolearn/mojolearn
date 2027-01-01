# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT A CALL OF mojolearn.tsml IS GIVEN AND ANSWERS: the request's words, the series read from it, the RESULT's fields. tsml/tsml_entry.mojo
states the operations.

THE REQUEST (descriptor; every word borrowed for the call):
  addresses (TS_ADDRESSES): the arrays by their places TA_*
  ints (TS_INTS): of array k its dtype word at 10 k, its rank at 10 k + 1, its extents from 10 k + 2 on; from 120 on the settings TP_*
  floats (TS_FLOATS): TF_* (two names of one word belong to two functions)
No state."""
from core.device_lent import LentAnswers
from core.device_route import DeviceRoute
from core.fn_entry_kit import FN_F32, FN_F64, FN_I32, FnArray, FnF64Ptr, FnIntPtr, FnResult, fn_array, fn_lent
from core.io.io_core import member_handoff_new, member_handoff_route
from core.member_dtypes import MEMBER_F32, MEMBER_I32
from core.member_kept import MemberKept, member_kept, member_kept_address
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_USER
from core.result_array import ResultArray, result_shaped
from std.math import isinf
from tsml.pairs import Warp
from tsml.run import SeriesSet, TsRun, measured

comptime TS_ADDRESSES = 12
comptime TS_INTS = 150
comptime TS_FLOATS = 8

comptime TA_X = 0           # the first series or set
comptime TA_Y = 1           # the second
comptime TA_GRAD = 2        # a gradient, or weights
comptime TA_START = 3       # a start, fitted centers, shapelets
comptime TA_LABELS = 4      # int32 labels
comptime TA_INTS = 5        # int32 settings of a fit: a kernel's four numbers, a feature's three, the shapelets' lengths and counts
comptime TA_BIAS = 6
comptime TA_WEIGHTS = 7
comptime TA_CHANNELS = 8    # int32
comptime TA_INTS2 = 9       # the same of the differences
comptime TA_BIAS2 = 10
comptime TA_CLASSES = 11    # int32

comptime TP_FORM = 120
comptime TP_KIND = 121      # 0 dtw, 1 soft-DTW, 2 the alignment kernel, 3 euclidean
comptime TP_BAND = 122      # global_constraint: 0 none, 1 sakoe_chiba, 2 itakura
comptime TP_RADIUS = 123
comptime TP_RADIUS_GIVEN = 124
comptime TP_SLOPE_GIVEN = 125
comptime TP_NORMALIZED = 126
comptime TP_COUNT = 127
comptime TP_MOST = 128
comptime TP_MOVES = 129
comptime TP_TRIES = 130
comptime TP_SEED = 131
comptime TP_WORD = 132      # a word of the function's own: how centers begin, how neighbours weigh
comptime TP_SIZE = 133
comptime TP_LIMIT = 134
comptime TP_BATCH = 135
comptime TP_LEAST = 136
comptime TP_GIVEN = 137     # whether float 6 is given, and float 7
comptime TP_GIVEN2 = 138
comptime TP_WARN = 139
comptime TP_LESS_MEANS = 140  # normalize: windows less their means and over their deviations
comptime TP_PART = 141      # a snippet's part: its times (0: by its share, float 4), and the rank of its distances (not given: float 5)
comptime TP_RANK = 142
comptime TP_RANK_GIVEN = 143
comptime TP_CLASSES = 144   # a member's own call: y holds the numbers 0 .. this less 1 of its classes (0: labels of any kind)
comptime TP_BY_SERIES = 145  # a scaler's per_timeseries: each series by its own numbers; 0: by those of all

comptime TF_GAMMA = 0
comptime TF_SIGMA = 1
comptime TF_SLOPE = 2
comptime TF_STOP = 3
comptime TF_RATE = 4
comptime TF_RIDGE = 5
comptime TF_FIRST = 6
comptime TF_SECOND = 7
comptime TF_POWER = 3       # (of the matrix profile's functions)
comptime TF_PART = 4        # (of snippets)
comptime TF_RANK = 5

comptime KIND_DTW = 0
comptime KIND_SOFT = 1
comptime KIND_GAK = 2
comptime KIND_EUCLID = 3


struct FitFields(Movable):
    """What a member's fit keeps, field by field in its function's order: the name, the dtype and the extents, and the words, in host
    memory or, in a library whose route is a GPU, in a slot of the state's own (core/member_kept.mojo), which the later calls read where
    it lies."""
    var route: DeviceRoute
    var there: Bool
    #: a field that is in a slot has no words here until an export brings them home
    var fields: List[ResultArray]
    var kept: List[MemberKept]

    def __init__(out self, route: DeviceRoute):
        self.route = route
        self.there = member_handoff_route(route)
        self.fields = List[ResultArray]()
        self.kept = List[MemberKept]()

    def place(mut self, name: String, dtype: Int, shape: List[Int], count: Int) raises -> Int:
        """One more field of `count` 32-bit words: where they are to be written."""
        if self.there:
            var slot = member_handoff_new(self.route, 1, max(count, 1), MEMBER_I32 if dtype == FN_I32 else MEMBER_F32)
            var own = member_kept(slot^)
            var address = member_kept_address(own)
            self.kept.append(own^)
            self.fields.append(result_shaped(name.copy(), dtype, shape, List[UInt8]()))
            return address
        var bytes = List[UInt8](unsafe_uninit_length=max(4 * count, 8))
        var address = Int(bytes.unsafe_ptr())
        self.kept.append(MemberKept())
        self.fields.append(result_shaped(name.copy(), dtype, shape, bytes^))
        return address


struct Request(ImplicitlyCopyable, Movable):
    """The request's three lists of words, and the public function's name."""
    var a: FnIntPtr
    var q: FnIntPtr
    var f: FnF64Ptr
    var who: StaticString
    #: a member's own call (tsml/tsml_member.mojo): the address of the FitFields that take a fit's answers in the place of a RESULT
    var home: Int
    #: ... or those of the memory the first and the second answer are written into, where no field is made (0: none), and whether each is
    #: the device's. Beside `home`: where the fit's labels go a second time (fit_predict)
    var to: Int
    var to2: Int
    var there: Bool
    var there2: Bool

    def __init__(out self, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, who: StaticString):
        self.a = a
        self.q = q
        self.f = f
        self.who = who
        self.home = 0
        self.to = 0
        self.to2 = 0
        self.there = False
        self.there2 = False

    def array(self, k: Int) raises -> FnArray:
        return fn_array(self.a, self.q, k, 10 * k + 1, 10 * k)

    def whole(self, k: Int) -> Int:
        return self.q[unsafe_offset=k]

    def real(self, k: Int) -> Float64:
        return self.f[unsafe_offset=k]

    def refused(self, text: String) -> Error:
        return Error("ValueError: mojolearn." + String(self.who) + ": " + text)

    def above_zero(self, k: Int, name: String) raises -> Float64:
        var x = self.real(k)
        if not (x > 0.0) or isinf(x):
            raise self.refused(name + " is a finite number above 0, got " + String(x))
        return x

    def at_least(self, k: Int, name: String, least: Int) raises -> Int:
        var x = self.whole(k)
        if x < least:
            raise self.refused(name + " is at least " + String(least) + ", got " + String(x))
        return x


struct Answers(Movable):
    """The RESULT's fields in the order they are put; of a member's call (`Request.home`, `Request.to`) the fields of its state, or
    its caller's memory."""
    var fields: FnResult
    var lent: LentAnswers
    #: the call is a member's own: no RESULT is made
    var members: Bool
    var home: Int
    var to: Int
    var to2: Int
    var there: Bool
    var there2: Bool

    def __init__(out self, there: Bool):
        self.fields = FnResult(List[String](), List[Int]())
        self.lent = LentAnswers(there)
        self.members = False
        self.home = 0
        self.to = 0
        self.to2 = 0
        self.there = False
        self.there2 = False

    def __init__(out self, there: Bool, q: Request):
        """The answers of a function that a member calls too."""
        self.fields = FnResult(List[String](), List[Int]())
        self.lent = LentAnswers(there)
        self.members = q.home != 0 or q.to != 0
        self.home = q.home
        self.to = q.to
        self.to2 = q.to2
        self.there = q.there
        self.there2 = q.there2

    def _written(mut self, mut r: TsRun, name: String, dtype: Int, shape: List[Int], at: Int, ints: Bool) raises -> Bool:
        """Whether the answer went to a member: a fit's field where the state keeps it, or into the caller's memory, the first at `to`, the
        next at `to2`."""
        if not self.members:
            return False
        var count = 1
        for k in range(len(shape)):  # small-loop(the answer's axes: at most 3)
            count *= shape[k]
        if self.home != 0:
            var state = MutPointer[FitFields, MutUntrackedOrigin](unsafe_from_address=self.home)
            var address = state[].place(name, dtype, shape, count)
            r.give_at(address, count, at, ints, state[].there)
            return True
        r.give_at(self.to, count, at, ints, self.there)
        self.to = self.to2
        self.there = self.there2
        self.to2 = 0
        return True

    def put(mut self, mut r: TsRun, name: String, shape: List[Int], at: Int) raises:
        """The numbers from word `at` on, as float32."""
        if self._written(r, name, FN_F32, shape, at, False):
            return
        var which = self.fields.named(name.copy(), FN_F32)
        r.give(self.fields, self.lent, which, shape, at)

    def put_bits(mut self, mut r: TsRun, name: String, shape: List[Int], at: Int) raises:
        """The float32 numbers whose bits are the ints from `at` on."""
        if self._written(r, name, FN_F32, shape, at, True):
            return
        var which = self.fields.named(name.copy(), FN_F32)
        r.give_ints(self.fields, self.lent, which, shape, at)

    def put_whole(mut self, mut r: TsRun, name: String, shape: List[Int], at: Int) raises:
        """The int32 words from `at` on."""
        if self._written(r, name, FN_I32, shape, at, True):
            return
        var which = self.fields.named(name.copy(), FN_I32)
        r.give_ints(self.fields, self.lent, which, shape, at)

    def also_whole(mut self, mut r: TsRun, count: Int, at: Int) raises:
        """The same int32 words into the memory of a caller that asked a fit for them too; nothing for any other call."""
        if self.home != 0 and self.to != 0:
            r.give_at(self.to, count, at, True, self.there)

    def put_numbers(mut self, name: String, values: List[Float64]) raises:
        """A few numbers the host went on by, as a float64 field."""
        var which = self.fields.named(name.copy(), FN_F64)
        var address = self.fields.alloc(which, [len(values)])
        if len(values) < 1:
            return
        var to = fn_lent[DType.float64](address, len(values))
        for k in range(len(values)):  # small-loop(a number an iteration)
            to[k] = values[k]

    def warn(mut self, q: Request, text: String):
        if q.whole(TP_WARN) != 0:
            self.fields.notice(MEMBER_NOTICE_CATEGORY_USER, "mojolearn." + String(q.who) + ": " + text)

    def mint(mut self, mut r: TsRun) raises -> Int:
        r.settle()
        if self.members:  # (a RESULT made here would have no holder to free it)
            return 0
        self.lent.give(self.fields)
        return self.fields.mint()


def one_series(mut r: TsRun, q: Request, k: Int, name: String) raises -> SeriesSet:
    """Array k, one series: (times,), or (times, d)."""
    var x = q.array(k)
    if not x.given() or x.rank() < 1 or x.rank() > 2 or x.count() < 1:
        raise q.refused(name + " is a series of at least one time, (times,) or (times, d)")
    var at = r.array(x)
    return measured(r, at, 1, x.dims[0], x.dims[1] if x.rank() == 2 else 1)


def series_set(mut r: TsRun, q: Request, k: Int, name: String) raises -> SeriesSet:
    """Array k, a set of series: (series, times, d), or (series, times); one list of numbers is one series."""
    var x = q.array(k)
    if not x.given() or x.rank() < 1 or x.rank() > 3 or x.count() < 1:
        raise q.refused(name + " is a set of series of at least one time, (series, times, d) or (series, times)")
    var at = r.array(x)
    if x.rank() == 1:
        return measured(r, at, 1, x.dims[0], 1)
    return measured(r, at, x.dims[0], x.dims[1], x.dims[2] if x.rank() == 3 else 1)


def looked(mut r: TsRun, q: Request) raises:
    """The refusal of a series that holds no number or one that is none before its padding. Waits."""
    r.checked(String(q.who), String("the series (but for trailing rows of NaN, which pad a shorter one) and the other arrays"))


def as_wide(q: Request, a: SeriesSet, b: SeriesSet) raises:
    if a.d != b.d:
        raise q.refused("the series of the two sides have as many coordinates, got " + String(a.d) + " and " + String(b.d))


def warp_of(q: Request, kind: Int) raises -> Warp:
    """The distance the call's settings name."""
    var w = Warp()
    if kind == KIND_SOFT:
        w.soft = True
        w.gamma = q.above_zero(TF_GAMMA, String("gamma"))
    if kind == KIND_GAK:
        w.soft = True
        w.gak = True
        var sigma = q.above_zero(TF_SIGMA, String("sigma"))
        w.scale = 1.0 / (2.0 * sigma * sigma)
        return w
    if kind == KIND_EUCLID:
        w.band = 1
        return w
    w.band = q.whole(TP_BAND)
    var by_radius = q.whole(TP_RADIUS_GIVEN) != 0
    var by_slope = q.whole(TP_SLOPE_GIVEN) != 0
    if w.band == 0:
        if by_radius and by_slope:
            raise q.refused("global_constraint is not given, and both sakoe_chiba_radius and itakura_max_slope are: say which one")
        w.band = 1 if by_radius else (2 if by_slope else 0)
    w.radius = q.whole(TP_RADIUS) if by_radius else 1
    w.slope = q.real(TF_SLOPE) if by_slope else 2.0
    if w.radius < 0:
        raise q.refused("sakoe_chiba_radius is at least 0, got " + String(w.radius))
    if not (w.slope >= 1.0) or isinf(w.slope):
        raise q.refused("itakura_max_slope is a finite number of 1 or more, got " + String(w.slope))
    return w


def set_weights(mut r: TsRun, q: Request, k: Int, count: Int) raises -> Int:
    """The weights of `count` series, or 1 each."""
    var x = q.array(k)
    if not x.given() or x.count() == 0:
        return r.filled(count, 1.0)
    if x.rank() != 1 or x.count() != count:
        raise q.refused("weights holds one number for each of the " + String(count) + " series")
    var at = r.array(x)
    r.check(at, count, True)
    var held = r.mark()
    var total = r.read(r.folded(at, count), 1)[0]  # (once a call that gives weights: a mean over no mass is no number)
    r.back(held)
    if total == 0.0:
        raise q.refused("weights holds a number above 0 for one series at least")
    return at
