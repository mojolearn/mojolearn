# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE TSML FAMILY AS MEMBERS (lane w1393, 2026-12-31; core/member_family_tsml.mojo): the estimators of time series, so that each is a step
of a Pipeline or a search, is saved and is cloned as every other. Kind 0 TimeSeriesKMeans, 1 KNeighborsTimeSeriesClassifier, 2 Rocket, 3
MiniRocket, 4 MultiRocket, 5 LearningShapelets.

NOTHING IS COMPUTED HERE. A fit, a transform, a prediction is the public function's own body (tsml/metric_calls.mojo,
tsml/kernel_calls.mojo), called with a request this file makes: the fields of a fit go to the state and not into a RESULT
(`Request.home`), an answer into the caller's memory (`Request.to`), so neither is copied on the way. The body runs on the library's own
column.

WHERE THE WORDS LIE (lane w1403). In a GPU library a fit's fields are written into slots of the state's own (tsml/request.mojo
`FitFields`, core/member_kept.mojo), and every later call reads them there: nothing of the fit is uploaded again. X, a classifier's y
and an answer are read and written where the caller has them: in its host memory, or in a hand-off slot, whose word the entry leaves in
the view (core/io/io_enter.mojo, core/member_handed_dst.mojo) and `_address` turns into the slot's device address. A field comes to the
host when it is exported, once (`_field_home`); an import's blocks go up once, at its end. On the host column the fields are lists.
The arrays of a construction (centers or shapelets to begin from, the sizes) are the caller's own few numbers, in host words.

NEW PARAMETERS (core/schema/tsml.json), TM_WORDS float64 words for every kind: [0] the kind; word k of 1 .. 23 is the request's int 120 + k
(tsml/request.mojo TP_*), 24 .. 31 its floats (TF_*); 32 .. 34 and 35 .. 37 the headers (given, rows, columns) of an array to begin from
and of LearningShapelets' rows (length, number), whose float32 numbers follow, two a word, in this order.

VIEWS: X as the caller gave it (MEMBER_X_AS_GIVEN: a shorter series ends in rows of NaN, which the body measures; it looks at the rest),
n x times, or of rank 3 with `x.steps` its second extent: (n, times, d), for the convolution kernels (n, channels, times). y int32 class
codes. An answer float32, codes and labels int32; kneighbors (query 1 of PREDICT) its distances in `dst` and its places in `y`.

BLOCKS: SCALARS float64 [the classes, then of each of TM_FIELDS fields its rank (-1: none) and three extents]; FAMILY + k field k of the
fit, as its function answers them (the fields of `_places`); by name only FAMILY + 20 + k field k's extents (a schema's shape_block) and
FAMILY + 30 the three extents of every field as int32 words, 0 where there is none (the attribute `_extents`, which tells a derivative
rule the sizes of what it reads: tsml/rule_rows_series.mojo).

The fitted state is OWNED here, in a process-wide store of fixed chunks (core/member_store.mojo). CARE: once per call."""
from std.memory import unsafe_memcpy
from core.abi.abi_core import (
    MemberCall, MemberMatrix, MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_FIT, MEMBER_OP_PREDICT,
    MEMBER_OP_PREDICT_PROBA, MEMBER_OP_TRANSFORM, MEMBER_OP_OUTPUTS, MEMBER_OP_EXPORT, MEMBER_OP_IMPORT, MEMBER_CAN_FIT, MEMBER_CAN_PREDICT,
    MEMBER_CAN_PREDICT_PROBA, MEMBER_CAN_TRANSFORM, MEMBER_CAN_EXPORT, MEMBER_CAN_IMPORT, MEMBER_CAN_CLASSIFIER, MEMBER_CAN_STEPS,
    MEMBER_GIL_FREE, MEMBER_IGNORES_Y, MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_BY_INDEX, MEMBER_IMPORT_DONE,
    MEMBER_FAMILY_QUERY, member_call_from_spans, member_unsupported,
)
from core.abi.abi_given import MEMBER_X_AS_GIVEN
from core.abi.abi_reads import MEMBER_READS_FIT_LABELS, MEMBER_READS_WIDE
from core.abi.abi_residency import (
    MEMBER_DEVICE_DST_CODES, MEMBER_DEVICE_DST_PREDICT, MEMBER_DEVICE_DST_TRANSFORM, MEMBER_DEVICE_X_FIT, MEMBER_DEVICE_X_PREDICT,
    MEMBER_DEVICE_X_QUERY, MEMBER_DEVICE_X_TRANSFORM, MEMBER_DEVICE_Y_FIT,
)
from core.cluster_member_words import member_words_f32_slots, member_words_take_f32
from core.device_lent import lent_address
from core.device_write import DEVICE_ARRAY_BIT
from core.fn_entry_kit import FN_F32, FN_F64, FN_I32, FnArray, FnF64Ptr, FnIntPtr, fn_as_f32, fn_field_dims
from core.io.io_core import member_handoff_input, member_handoff_read, member_handoff_route
from core.io.io_enter import MemberHanded
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32
from core.member_handed_dst import MemberHandedDst, MemberHandedSecond, member_second_there
from core.member_kept import MemberKept, member_kept, member_kept_address
from core.member_refusals import member_not_fitted
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.member_store import MemberStore
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.resident_upload_count import handoff_crossing_note
from core.result_array import ResultArray, result_shaped
from tsml.kernel_calls import mini_fit, mini_transform, rocket_fit, rocket_transform, shapelets_apply, shapelets_fit
from tsml.metric_calls import cluster_apply, cluster_fit, neighbours_apply, neighbours_fit
from tsml.request import (
    FitFields, Request, TA_BIAS, TA_BIAS2, TA_CHANNELS, TA_CLASSES, TA_INTS, TA_INTS2, TA_LABELS, TA_START, TA_WEIGHTS, TA_X, TF_GAMMA,
    TP_CLASSES, TP_COUNT, TP_FORM, TS_ADDRESSES, TS_FLOATS, TS_INTS,
)
from tsml.words import MR_KERNELS

comptime TM_CLUSTER = 0
comptime TM_NEIGHBOURS = 1
comptime TM_ROCKET = 2
comptime TM_MINI = 3
comptime TM_MULTI = 4
comptime TM_SHAPELETS = 5
comptime TM_KINDS = 6

comptime TM_WORDS = 38
comptime TM_SETTINGS = 23  # the words of the request's ints: 1 .. 23
comptime TM_FLOATS = 24    # the first word of its floats
comptime TM_START = 32     # the header of an array to begin from
comptime TM_SIZES = 35     # and of LearningShapelets' rows
comptime TM_FIELDS = 5     # the most fields of a fit
comptime TM_SCALARS = 1 + 4 * TM_FIELDS
comptime TM_EXTENTS = MEMBER_BLOCK_FAMILY + 20
comptime TM_SHAPES = MEMBER_BLOCK_FAMILY + 30
comptime TM_QUERY_NEAREST = 1

comptime _CHUNK = 256
comptime _INDEX_SPAN = 16777216

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]


struct TsmlMemberSlot(Copyable, Movable, Defaultable):
    var words: List[Float64]
    var fitted: Bool
    #: MEMBER_BLOCK_SCALARS (module note)
    var scalars: List[Float64]
    #: what the fit answered, in its function's order; a field that lies in a slot has its extents here, and its words once it was exported
    var fields: List[ResultArray]
    #: by field its slot; an empty one where the field lies on the host
    var kept: List[MemberKept]
    #: the block TM_SHAPES
    var shapes: List[Int32]

    def __init__(out self):
        self.words = List[Float64]()
        self.fitted = False
        self.scalars = List[Float64](length=TM_SCALARS, fill=0.0)
        self.fields = List[ResultArray]()
        self.kept = List[MemberKept]()
        self.shapes = List[Int32](length=3 * TM_FIELDS, fill=Int32(0))

    def kind(self) -> Int:
        return Int(self.words[0])

    def classes(self) -> Int:
        return Int(self.scalars[0])

    def count(self) -> Int:
        """n_clusters, n_neighbors or num_kernels."""
        return Int(self.words[TP_COUNT - TP_FORM])


# (V2: the slots of a fit's fields, `kept`, and their extents as whole numbers, `shapes`)
comptime _STORE = MemberStore[TsmlMemberSlot, "MojolearnTsmlMemberStoreV2", 2, "TSML", _CHUNK, _INDEX_SPAN]
comptime _Slot = MutPointer[TsmlMemberSlot, MutUntrackedOrigin]
comptime _Call = MutPointer[MemberCall, MutUntrackedOrigin]


def _who(kind: Int) -> StaticString:
    """The name of a refusal's words, as the functions' entry says it."""
    if kind == TM_CLUSTER:
        return "tsml.TimeSeriesKMeans"
    if kind == TM_NEIGHBOURS:
        return "tsml.KNeighborsTimeSeriesClassifier"
    if kind == TM_ROCKET:
        return "tsml.Rocket"
    if kind == TM_MINI:
        return "tsml.MiniRocket"
    return "tsml.MultiRocket" if kind == TM_MULTI else "tsml.LearningShapelets"


def _name(kind: Int) -> String:
    """The estimator's own name."""
    return String(String(_who(kind))[byte=5:])


def _classifies(kind: Int) -> Bool:
    return kind == TM_NEIGHBOURS or kind == TM_SHAPELETS


def _transforms(kind: Int) -> Bool:
    return not _classifies(kind)


def _places(kind: Int) -> List[Int]:
    """Of each field of a kind's fit the request's array that what is made of the fit reads it as; -1: it reads it not."""
    if kind == TM_CLUSTER:  # cluster_centers_, labels_, inertia_, n_iter_
        return [TA_START, -1, -1, -1]
    if kind == TM_NEIGHBOURS:  # X_fit_, y_fit_, classes_
        return [TA_START, TA_LABELS, TA_CLASSES]
    if kind == TM_ROCKET:  # parameters_, channels_, biases_, weights_
        return [TA_INTS, TA_CHANNELS, TA_BIAS, TA_WEIGHTS]
    if kind == TM_MINI:  # parameters_, biases_
        return [TA_INTS, TA_BIAS]
    if kind == TM_MULTI:  # and of the differences
        return [TA_INTS, TA_BIAS, TA_INTS2, TA_BIAS2]
    return [TA_START, TA_WEIGHTS, TA_BIAS, TA_CLASSES, -1]  # shapelets_, coef_, intercept_, classes_, loss_


def _whole_field(kind: Int, k: Int) -> Bool:
    """Whether field k of a kind's fit holds int32 numbers."""
    if kind == TM_CLUSTER:
        return k == 1 or k == 3
    if kind == TM_NEIGHBOURS:
        return k >= 1
    if kind == TM_ROCKET:
        return k <= 1
    if kind == TM_SHAPELETS:
        return k == 3
    return k % 2 == 0


# ---------------------------------------------------------------- the request


def _address(m: MemberMatrix) raises -> Int:
    """Where a view's words lie: its host address, or the device address of the slot whose word the entry left in it."""
    if m.data >= 0:
        return m.data
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error("RuntimeError: mojolearn core: the CPU library was lent an array on a device")
    else:
        return lent_address(m.data, m.rows * m.cols * (2 if m.dtype == MEMBER_F64 else 1))


struct _Ask(Movable):
    """One call of a function's body: its words and the numbers they name that no other owns. Kept by name past the call (`keep`)."""
    var a: List[Int]
    var q: List[Int]
    var f: List[Float64]
    var x: List[Float32]
    var start: List[Float32]
    var sizes: List[Int32]

    def __init__(out self, slot: _Slot, form: Int):
        """The state's own settings; no array yet."""
        self.a = List[Int](length=TS_ADDRESSES, fill=0)
        self.q = List[Int](length=TS_INTS, fill=0)
        self.f = List[Float64](length=TS_FLOATS, fill=0.0)
        self.x = List[Float32]()
        self.start = List[Float32]()
        self.sizes = List[Int32]()
        for k in range(1, TM_SETTINGS + 1):  # small-loop(the settings' words)
            self.q[TP_FORM + k] = Int(slot[].words[k])
        for k in range(TS_FLOATS):  # small-loop(the settings' floats)
            self.f[TF_GAMMA + k] = slot[].words[TM_FLOATS + k]
        self.q[TP_FORM] = form

    def array(mut self, k: Int, address: Int, dtype: Int, dims: List[Int]):
        """Array k of the request (tsml/request.mojo: its dtype word, its rank, its extents)."""
        self.a[k] = address
        self.q[10 * k] = dtype
        self.q[10 * k + 1] = len(dims)
        for j in range(len(dims)):  # small-loop(the array's axes: at most 3)
            self.q[10 * k + 2 + j] = dims[j]

    def lent(mut self, k: Int, m: MemberMatrix, dtype: Int, dims: List[Int]) raises:
        """Array k: the caller's own view, where it lies."""
        self.array(k, _address(m), dtype | DEVICE_ARRAY_BIT if m.data < 0 else dtype, dims)

    def series(mut self, call: _Call, kind: Int) raises:
        """X, in its own dtype where that is float32 or float64, which every body reads; whole numbers cast once over the host's cores."""
        var x = call[].x
        if x.rows < 1 or x.cols < 1 or x.data == 0:
            raise Error("ValueError: mojolearn." + String(_who(kind)) + ": X is a set of series of at least one time")
        if x.home != 0 or x.stride != x.cols or x.offset != 0:
            raise Error("TypeError: mojolearn." + String(_who(kind)) + ": X is read as a dense array")
        var dims: List[Int] = [x.rows, x.cols]
        if x.steps > 0:
            if x.cols % x.steps != 0:
                raise Error("ValueError: mojolearn." + String(_who(kind)) + ": X has " + String(x.cols)
                            + " numbers a series, not a multiple of its second extent " + String(x.steps))
            dims = [x.rows, x.steps, x.cols // x.steps]
        if x.dtype == MEMBER_F32 or x.dtype == MEMBER_F64:
            self.lent(TA_X, x, FN_F32 if x.dtype == MEMBER_F32 else FN_F64, dims)
            return
        var cast = fn_as_f32(FnArray(x.data, x.dtype, dims.copy()))
        swap(self.x, cast.held)
        self.array(TA_X, Int(self.x.unsafe_ptr()), FN_F32, dims)

    def fit_of(mut self, slot: _Slot) raises:
        """The fitted arrays, where the state keeps them."""
        var places = _places(slot[].kind())
        for k in range(len(places)):  # small-loop(the fit's fields: at most 5)
            if places[k] < 0:
                continue
            var dims = fn_field_dims(slot[].fields[k])
            if len(slot[].kept[k]) > 0:
                self.array(places[k], member_kept_address(slot[].kept[k]), slot[].fields[k].dtype | DEVICE_ARRAY_BIT, dims)
            else:
                comptime if not MEMBER_ROUTE_COLUMN_HOST:
                    handoff_crossing_note()  # (a field that lies on the host in a GPU library goes up at every call: counted)
                self.array(places[k], Int(slot[].fields[k].data.unsafe_ptr()), slot[].fields[k].dtype, dims)

    def given(mut self, slot: _Slot, call: _Call) raises:
        """The arrays a construction gave: centers or shapelets to begin from, of X's d, and the rows (length, number)."""
        var kind = slot[].kind()
        var at = TM_WORDS
        var words = Int(slot[].words.unsafe_ptr())
        if slot[].words[TM_START] != 0.0:
            var rows = Int(slot[].words[TM_START + 1])
            var wide = Int(slot[].words[TM_START + 2])
            var d = call[].x.cols // call[].x.steps if call[].x.steps > 0 else 1
            if rows < 1 or wide < 1 or wide % d != 0:
                raise Error("ValueError: mojolearn." + String(_who(kind)) + ": " + ("init" if kind == TM_CLUSTER else "init_shapelets")
                            + " holds series of X's " + String(d) + " coordinates, (k, times, " + String(d) + ")")
            self.start = member_words_take_f32(words, at, rows * wide)
            at += member_words_f32_slots(rows * wide)
            self.array(TA_START, Int(self.start.unsafe_ptr()), FN_F32, [rows, wide // d, d])
        if slot[].words[TM_SIZES] != 0.0:
            var rows = Int(slot[].words[TM_SIZES + 1])
            var wide = Int(slot[].words[TM_SIZES + 2])
            var numbers = member_words_take_f32(words, at, rows * wide)
            if rows < 1 or wide != 2:
                raise Error("ValueError: mojolearn." + String(_who(kind)) + ": n_shapelets_per_size holds rows (length, number of shapelets)")
            for k in range(2 * rows):  # small-loop(the sizes: a handful)
                if numbers[k] != Float32(Int32(numbers[k])):
                    raise Error("ValueError: mojolearn." + String(_who(kind)) + ": n_shapelets_per_size holds whole numbers")
                self.sizes.append(Int32(numbers[k]))
            self.array(TA_INTS, Int(self.sizes.unsafe_ptr()), FN_I32, [rows, 2])

    def request(mut self, kind: Int) -> Request:
        return Request(FnIntPtr(unsafe_from_address=Int(self.a.unsafe_ptr())), FnIntPtr(unsafe_from_address=Int(self.q.unsafe_ptr())),
                       FnF64Ptr(unsafe_from_address=Int(self.f.unsafe_ptr())), _who(kind))

    def keep(self):
        """Named after the last read of the words and the arrays."""
        pass


# ---------------------------------------------------------------- NEW, FIT


def _new(call: _Call) raises:
    var total = call[].param_count
    if total < TM_WORDS or not call[].params:
        raise Error(String("ValueError: mojolearn core C API: mojolearn_member_*: a TSML member takes ") + String(TM_WORDS) + " parameter words")
    var source = _F64P(unsafe_from_address=call[].params)
    var kind = Int(source[unsafe_offset=0])
    if Float64(kind) != source[unsafe_offset=0] or kind < 0 or kind >= TM_KINDS:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: TSML member kind " + String(source[unsafe_offset=0])
                    + " is not published")
    var count = TM_WORDS
    for at in [TM_START, TM_SIZES]:  # small-loop(the two arrays' headers)
        if source[unsafe_offset=at] != 0.0:
            count += member_words_f32_slots(Int(source[unsafe_offset=at + 1]) * Int(source[unsafe_offset=at + 2]))
    if total != count:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + _name(kind) + " member takes " + String(count)
                    + " parameter words, got " + String(total))
    var state = TsmlMemberSlot()
    state.words = List[Float64](unsafe_uninit_length=count)
    unsafe_memcpy(dest=state.words.unsafe_ptr(), src=source, count=count)
    call[].state = _STORE.mint(state^)


def _extents(slot: _Slot, classes: Int):
    """The blocks of numbers that describe the fields the state holds."""
    slot[].scalars = List[Float64](length=TM_SCALARS, fill=0.0)
    slot[].shapes = List[Int32](length=3 * TM_FIELDS, fill=Int32(0))
    slot[].scalars[0] = Float64(classes)
    for k in range(TM_FIELDS):  # small-loop(the fields)
        if k >= len(slot[].fields):
            slot[].scalars[1 + 4 * k] = -1.0
            continue
        var dims = fn_field_dims(slot[].fields[k])
        slot[].scalars[1 + 4 * k] = Float64(len(dims))
        for j in range(len(dims)):  # small-loop(a field's axes: at most 3)
            slot[].scalars[2 + 4 * k + j] = Float64(dims[j])
            slot[].shapes[3 * k + j] = Int32(dims[j])


def _fit(slot: _Slot, call: _Call) raises:
    var kind = slot[].kind()
    var wanted = call[].fit_output
    if wanted != 0 and not (wanted == MEMBER_OP_TRANSFORM and _transforms(kind)) and not (wanted == MEMBER_OP_PREDICT and kind == TM_CLUSTER):
        member_unsupported(_name(kind), wanted)
    if call[].weights.rows > 0:
        raise Error("TypeError: " + _name(kind) + ".fit() got an unexpected keyword argument 'sample_weight'")
    var ask = _Ask(slot, 1 if kind == TM_MULTI else 0)
    ask.series(call, kind)
    ask.given(slot, call)
    if _classifies(kind):
        var y = call[].y
        if not y.dense_host(MEMBER_I32) or y.rows != call[].x.rows or y.cols > 1 or call[].classes < 1:
            raise Error("ValueError: mojolearn." + String(_who(kind)) + ": y holds one label for each of the " + String(call[].x.rows) + " series")
        ask.lent(TA_LABELS, y, FN_I32, [y.rows])
        ask.q[TP_CLASSES] = call[].classes  # (the caller's own numbers of its classes: one that a fold has no series of is among them)
    var made = FitFields(call[].route)
    var q = ask.request(kind)
    q.home = Int(MutPointer(to=made))
    if wanted == MEMBER_OP_PREDICT:  # (the fit's labels go to the caller too)
        q.to = _dst(call[].dst, call[].x.rows, 1, MEMBER_I32, kind)
        q.there = call[].dst.data < 0
    if kind == TM_CLUSTER:
        _ = cluster_fit(q)
    elif kind == TM_NEIGHBOURS:
        _ = neighbours_fit(q)
    elif kind == TM_ROCKET:
        _ = rocket_fit(q)
    elif kind == TM_SHAPELETS:
        _ = shapelets_fit(q)
    else:
        _ = mini_fit(q)
    ask.keep()
    if len(made.fields) != len(_places(kind)):  # (also names the fields after the body wrote them)
        raise Error("RuntimeError: mojolearn core: " + _name(kind) + "'s fit answered " + String(len(made.fields)) + " fields")
    slot[].fitted = False
    swap(slot[].fields, made.fields)
    swap(slot[].kept, made.kept)  # (the slots of the fit before go with `made`)
    _extents(slot, call[].classes if _classifies(kind) else 0)
    slot[].fitted = True
    if wanted == MEMBER_OP_TRANSFORM:
        _apply(slot, call, MEMBER_OP_TRANSFORM)


# ---------------------------------------------------------------- what is made of a fit


def _width(slot: _Slot, operation: Int, nearest: Bool, classes: Int) raises -> Int:
    """The columns of an answer, of the fit or, before it, of the one to come."""
    var kind = slot[].kind()
    if nearest or (operation == MEMBER_OP_TRANSFORM and kind == TM_CLUSTER):
        return slot[].count()
    if operation == MEMBER_OP_PREDICT:
        return 1
    if operation == MEMBER_OP_PREDICT_PROBA:
        return slot[].classes() if slot[].fitted else classes
    if kind == TM_ROCKET:
        return 2 * slot[].count()
    if slot[].fitted:
        return slot[].fields[0].cols if kind == TM_MINI else 4 * (slot[].fields[0].cols + slot[].fields[2].cols)
    return (1 if kind == TM_MINI else 8) * (slot[].count() // MR_KERNELS * MR_KERNELS)


def _dst(m: MemberMatrix, rows: Int, cols: Int, dtype: Int, kind: Int) raises -> Int:
    """Where the caller's array for an answer of rows x cols lies: a dense view."""
    if m.data == 0 or m.home != 0 or m.stride != m.cols or m.offset != 0 or m.rows != rows or m.cols != cols or m.dtype != dtype:
        raise Error("ValueError: mojolearn." + String(_who(kind)) + ": an answer's buffer is a dense array of " + String(rows) + " x "
                    + String(cols) + (", int32" if dtype == MEMBER_I32 else ", float32"))
    return _address(m)


def _serves(kind: Int, operation: Int) -> Bool:
    if operation == MEMBER_OP_PREDICT:
        return kind == TM_CLUSTER or _classifies(kind)
    return _classifies(kind) if operation == MEMBER_OP_PREDICT_PROBA else _transforms(kind)


def _nearest(slot: _Slot, call: _Call, operation: Int) raises -> Bool:
    """Whether the call is kneighbors; a query of any other number is refused."""
    if (call[].flags & MEMBER_FAMILY_QUERY) == 0:
        return False
    if slot[].kind() != TM_NEIGHBOURS or operation != MEMBER_OP_PREDICT or call[].block != TM_QUERY_NEAREST:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + _name(slot[].kind()) + " member has no query "
                    + String(call[].block))
    return True


def _apply(slot: _Slot, call: _Call, operation: Int) raises:
    """transform, predict, predict_proba and kneighbors, into the caller's memory."""
    var kind = slot[].kind()
    if not _serves(kind, operation):
        member_unsupported(_name(kind), operation)
    if not slot[].fitted:
        member_not_fitted(_name(kind))
    var nearest = operation == MEMBER_OP_PREDICT and _nearest(slot, call, operation)
    var rows = call[].x.rows
    var cols = _width(slot, operation, nearest, 0)
    var codes = operation == MEMBER_OP_PREDICT and not nearest
    var to = _dst(call[].dst, rows, cols, MEMBER_I32 if codes else MEMBER_F32, kind)
    # (the forms of tsml/tsml_entry.mojo: cluster_apply's transform 1; neighbours_apply's and shapelets_apply's predict_proba 1 and
    # kneighbors 2; mini_transform's MultiRocket 1)
    var form = 2 if nearest else (1 if operation == MEMBER_OP_PREDICT_PROBA or kind == TM_MULTI else 0)
    if kind == TM_CLUSTER and operation == MEMBER_OP_TRANSFORM:
        form = 1
    var ask = _Ask(slot, form)
    ask.series(call, kind)
    ask.fit_of(slot)
    var q = ask.request(kind)
    q.to = to
    q.there = call[].dst.data < 0
    if nearest:
        q.to2 = _dst(call[].y, rows, cols, MEMBER_I32, kind)
        q.there2 = call[].y.data < 0
    if kind == TM_CLUSTER:
        _ = cluster_apply(q)
    elif kind == TM_NEIGHBOURS:
        _ = neighbours_apply(q)
    elif kind == TM_ROCKET:
        _ = rocket_transform(q)
    elif kind == TM_SHAPELETS:
        _ = shapelets_apply(q)
    else:
        _ = mini_transform(q)
    ask.keep()


def _outputs(call: _Call) raises:
    """The columns and dtype of an answer, of the fit or, before it, of the one to come."""
    var held = TsmlMemberSlot()
    var slot = _Slot(unsafe_from_address=Int(MutPointer(to=held)))
    if call[].state != 0:
        slot = _Slot(unsafe_from_address=_STORE.lookup(call[].state))
    elif call[].params and call[].param_count >= TM_WORDS:
        held.words = List[Float64](unsafe_uninit_length=TM_WORDS)
        unsafe_memcpy(dest=held.words.unsafe_ptr(), src=_F64P(unsafe_from_address=call[].params), count=TM_WORDS)
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a TSML member's answer is sized from its state or its words")
    var asked = call[].flags & 255
    if (asked != MEMBER_OP_PREDICT and asked != MEMBER_OP_PREDICT_PROBA and asked != MEMBER_OP_TRANSFORM) or not _serves(slot[].kind(), asked):
        member_unsupported(_name(slot[].kind()), asked)
    var nearest = _nearest(slot, call, asked)
    if nearest and not slot[].fitted:
        member_not_fitted(_name(slot[].kind()))
    call[].out_cols = _width(slot, asked, nearest, call[].classes)
    call[].out_dtype = MEMBER_I32 if asked == MEMBER_OP_PREDICT and not nearest else MEMBER_F32
    if nearest:
        call[].dst.rows = call[].x.rows
        call[].dst.cols = call[].out_cols
        call[].classes = 0
        if member_handoff_route(call[].route):
            member_second_there(call)  # (the distances and the places are both left in slots)
    _ = len(held.words)  # (read through `slot` above)


# ---------------------------------------------------------------- EXPORT, IMPORT


def _field_home(slot: _Slot, k: Int) raises:
    """Field k's words on the host: read out of its slot once, the first time they are asked; one length test for any other export."""
    if len(slot[].kept[k]) == 0 or len(slot[].fields[k].data) > 0:
        return
    var bytes = List[UInt8](unsafe_uninit_length=max(4 * slot[].fields[k].count(), 8))
    member_handoff_read(slot[].kept[k][0][].slot, Int(bytes.unsafe_ptr()))
    var home = result_shaped(slot[].fields[k].name.copy(), slot[].fields[k].dtype, fn_field_dims(slot[].fields[k]), bytes^)
    slot[].fields[k] = home^


def _fields_there(slot: _Slot, call: _Call) raises:
    """A loaded state's fields, which an import left on the host, in slots of the state's own; nothing on the host column."""
    slot[].kept = List[MemberKept]()
    var there = member_handoff_route(call[].route)
    for k in range(len(slot[].fields)):  # small-loop(the fields: at most 5)
        if not there:
            slot[].kept.append(MemberKept())
            continue
        var own = member_handoff_input(call[].route, Int(slot[].fields[k].data.unsafe_ptr()), 1, slot[].fields[k].count())
        own.dtype = MEMBER_I32 if slot[].fields[k].dtype == FN_I32 else MEMBER_F32
        slot[].kept.append(member_kept(own^))


def _export(slot: _Slot, call: _Call) raises:
    """A view of one fitted block, valid until this state's next fit, import or free."""
    var kind = slot[].kind()
    if not slot[].fitted:
        member_not_fitted(_name(kind))
    var fields = len(slot[].fields)
    var block = call[].block
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        if block < 0 or block > fields:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + _name(kind) + " member has no fitted block index "
                        + String(block))
        block = MEMBER_BLOCK_SCALARS if block == 0 else MEMBER_BLOCK_FAMILY + block - 1
    if block == MEMBER_BLOCK_SCALARS:
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, TM_SCALARS, MEMBER_F64)
    elif block >= MEMBER_BLOCK_FAMILY and block < MEMBER_BLOCK_FAMILY + fields:
        var k = block - MEMBER_BLOCK_FAMILY
        var dims = fn_field_dims(slot[].fields[k])
        var rows = dims[0] if len(dims) > 1 else 1
        var cols = 1
        for j in range(1 if len(dims) > 1 else 0, len(dims)):  # small-loop(a field's axes: at most 3)
            cols *= dims[j]
        _field_home(slot, k)
        call[].dst = MemberMatrix(Int(slot[].fields[k].data.unsafe_ptr()), rows, cols, MEMBER_I32 if _whole_field(kind, k) else MEMBER_F32)
    elif block == TM_SHAPES:
        call[].dst = MemberMatrix(Int(slot[].shapes.unsafe_ptr()), 1, 3 * TM_FIELDS, MEMBER_I32)
    elif block >= TM_EXTENTS and block < TM_EXTENTS + fields:
        var k = block - TM_EXTENTS
        var rank = Int(slot[].scalars[1 + 4 * k])
        if rank < 1:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a number of " + _name(kind) + " has no extents")
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()) + 8 * (2 + 4 * k), 1, rank, MEMBER_F64)
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + _name(kind) + " member has no fitted block " + String(block))
    call[].block = block
    call[].out_cols = fields + 1


def _import(slot: _Slot, call: _Call) raises:
    """The fitted state from its saved blocks, the scalars first; the last (MEMBER_IMPORT_DONE) checks the numbers against the extents."""
    var kind = slot[].kind()
    var block = call[].block
    var x = call[].x
    var size = x.rows * x.cols
    var fields = len(_places(kind))
    slot[].fitted = False
    if block == MEMBER_BLOCK_SCALARS:
        if not x.dense_host(MEMBER_F64) or size != TM_SCALARS:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the " + _name(kind) + " scalars block is " + String(TM_SCALARS)
                        + " host float64 words")
        unsafe_memcpy(dest=slot[].scalars.unsafe_ptr(), src=_F64P(unsafe_from_address=x.data), count=TM_SCALARS)
        slot[].fields = List[ResultArray]()
    elif block >= MEMBER_BLOCK_FAMILY and block < MEMBER_BLOCK_FAMILY + fields:
        var k = block - MEMBER_BLOCK_FAMILY
        var dtype = MEMBER_I32 if _whole_field(kind, k) else MEMBER_F32
        var rank = Int(slot[].scalars[1 + 4 * k])
        if k != len(slot[].fields) or rank < 0 or rank > 3 or not x.dense_host(dtype):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + _name(kind)
                        + " state is given its scalars, then its blocks in their order, in their own dtypes")
        var dims = List[Int]()
        var count = 1
        for j in range(rank):  # small-loop(a field's axes: at most 3)
            dims.append(Int(slot[].scalars[2 + 4 * k + j]))
            if dims[j] < 0 or dims[j] > size:
                raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted block of " + _name(kind) + " is not of its extents")
            count *= dims[j]
        if count != size:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted block of " + _name(kind) + " is not of its extents")
        var bytes = List[UInt8](unsafe_uninit_length=max(4 * count, 8))
        unsafe_memcpy(dest=bytes.unsafe_ptr(), src=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=x.data), count=4 * count)
        slot[].fields.append(result_shaped(String("field"), FN_I32 if dtype == MEMBER_I32 else FN_F32, dims, bytes^))
    elif block != 0 or (call[].flags & MEMBER_IMPORT_DONE) == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + _name(kind) + " member has no fitted block " + String(block))
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return
    if len(slot[].fields) != fields or not _whole_state(slot, call[].classes):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted " + _name(kind)
                    + " state needs its scalars and its fitted blocks, of sizes that belong together")
    _fields_there(slot, call)
    _extents(slot, slot[].classes())
    slot[].fitted = True


def _whole_state(slot: _Slot, classes: Int) -> Bool:
    """The extents of a loaded state against each other and against the classes the file names."""
    var kind = slot[].kind()
    if _classifies(kind) and (slot[].classes() < 1 or (classes > 0 and classes != slot[].classes())):
        return False
    ref s = slot[].scalars
    if kind == TM_CLUSTER:
        return s[1] == 3.0 and s[2] == Float64(slot[].count())
    if kind == TM_NEIGHBOURS:
        return s[1] == 3.0 and s[6] == s[2] and s[10] == s[0]
    if kind == TM_ROCKET:
        return s[1] == 2.0 and s[2] == 4.0 and s[3] == Float64(slot[].count()) and s[6] == s[3] and s[10] == s[3] and s[14] == s[3]
    if kind == TM_SHAPELETS:
        return s[1] == 3.0 and s[6] == s[2] and s[7] == s[0] and s[10] == s[0] and s[14] == s[0]
    return s[1] == 2.0 and s[2] == 3.0 and s[6] == s[3] and (kind == TM_MINI or (s[9] == 2.0 and s[10] == 3.0 and s[14] == s[11]))


# ---------------------------------------------------------------- the entry


def _capabilities(kind: Int) -> Int:
    """MEMBER_GIL_FREE: no operation touches CPython; the store has its lock, a body's arena is the call's own."""
    var all = (MEMBER_CAN_FIT | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT | MEMBER_CAN_STEPS | MEMBER_X_AS_GIVEN | MEMBER_GIL_FREE)
    if _classifies(kind):
        return all | MEMBER_CAN_PREDICT | MEMBER_CAN_PREDICT_PROBA | MEMBER_CAN_CLASSIFIER
    return all | MEMBER_IGNORES_Y | MEMBER_CAN_TRANSFORM | (MEMBER_CAN_PREDICT if kind == TM_CLUSTER else 0)


def _there(kind: Int) -> Int:
    """Which operations of a kind read a hand-off slot and leave their answer in one, in a GPU library: all of them."""
    if _classifies(kind):
        return (MEMBER_DEVICE_X_FIT | MEMBER_DEVICE_Y_FIT | MEMBER_DEVICE_X_PREDICT | MEMBER_DEVICE_DST_PREDICT | MEMBER_DEVICE_DST_CODES
                | (MEMBER_DEVICE_X_QUERY if kind == TM_NEIGHBOURS else 0))
    var all = MEMBER_DEVICE_X_FIT | MEMBER_DEVICE_X_TRANSFORM | MEMBER_DEVICE_DST_TRANSFORM
    return all | (MEMBER_DEVICE_X_PREDICT | MEMBER_DEVICE_DST_CODES if kind == TM_CLUSTER else 0)


def _tsml_member(operation: Int, address: Int) raises -> Int:
    var call = _Call(unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        call[].reads = MEMBER_READS_WIDE | MEMBER_READS_FIT_LABELS  # (float64 words as given; TimeSeriesKMeans.fit_predict's labels)
        if call[].state != 0:
            var kind = _STORE.state(call[].state)[].kind()
            return _capabilities(kind) | (_there(kind) if member_handoff_route(call[].route) else 0)
        return (_capabilities(TM_CLUSTER) | _capabilities(TM_NEIGHBOURS)) & ~MEMBER_IGNORES_Y
    if operation == MEMBER_OP_NEW:
        _new(call)
        return 0
    if operation == MEMBER_OP_FREE:
        _ = _STORE.release(call[].state)  # the state's lists are freed here, after the store's unlock
        call[].state = 0
        return 0
    if operation == MEMBER_OP_OUTPUTS:
        _outputs(call)
        return 0
    var slot = _Slot(unsafe_from_address=_STORE.lookup(call[].state))
    if call[].row_index.rows > 0:
        raise Error("mojolearn: internal error (please report it): a TSML member takes no row index (the caller gathers the series)")
    if operation == MEMBER_OP_FIT:
        _fit(slot, call)
    elif operation == MEMBER_OP_PREDICT or operation == MEMBER_OP_PREDICT_PROBA or operation == MEMBER_OP_TRANSFORM:
        _apply(slot, call, operation)
    elif operation == MEMBER_OP_EXPORT:
        _export(slot, call)
    elif operation == MEMBER_OP_IMPORT:
        _import(slot, call)
    else:
        member_unsupported(_name(slot[].kind()), operation)
    return 0


def tsml_member_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int, context: Int,
                   sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of the TSML family (schema `MEMBER_ABI`) on this library's column. A hand-off X, y or answer is its slot's word
    in the call while the operation runs, and the caller's view again after it, returned or raised."""
    try:
        var address = member_call_from_spans(operation, aa, na, np, nf)
        var call = _Call(unsafe_from_address=address)
        # (the bodies look at the words of X themselves: a shorter series ends in rows of NaN)
        var handed = MemberHanded(call, operation, "TSML", True, True, True)
        var word = 0
        try:
            var left = MemberHandedDst(call, operation, "TSML", True)
            try:
                var second = MemberHandedSecond(call)  # (kneighbors' places beside its distances)
                try:
                    if left.predicts and not left.open_codes(call):
                        left.refuse(_name(_STORE.state(call[].state)[].kind()),
                                    operation != MEMBER_OP_PREDICT_PROBA and (call[].flags & MEMBER_FAMILY_QUERY) == 0)
                        left.open_slot(call)
                    word = _tsml_member(operation, address)
                finally:
                    second.close(call)
            finally:
                left.close(call)
        finally:
            handed.close(call)
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
