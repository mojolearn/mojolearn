# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""DummyClassifier (kind 0) and DummyRegressor (kind 1) as MEMBERS (core/member_abi.mojo; lane w743, 2026-12-23;
scikit-learn 1.9.1 sklearn/dummy.py). No Python.

HOST ON EVERY COLUMN, AND WHY: X is never read (its row count is the size of the answer, MEMBER_X_AS_GIVEN: no cast,
no scan), y is the call's host array, the fit is one pass over it (x_prep/dummy_run.mojo) and an answer is a constant
or one counter draw a row, written into the caller's host array. A device pass would move y there and the answer back
for less work than the moves.

MEMBER_OP_NEW parameters, float64 words:
  DummyClassifier (DUMMY_CLASSIFIER_WORDS): 0 kind; 1 strategy (0 prior, 1 most_frequent, 2 stratified, 3 uniform,
    4 constant); 2 a constant was given; 3 random_state, its low 32 bits.
  DummyRegressor (DUMMY_REGRESSOR_WORDS, then an array constant's values): 0 kind; 1 strategy (0 mean, 1 median,
    2 quantile, 3 constant); 2 the values after the words; 3 the constant's form (0 None, 1 a number, 2 an array);
    4 the number; 5 quantile (-1: None).

FIT reads the classifier's y as the core's int32 codes, rows x outputs, with each output's class count, and the
regressor's as float32, rows x outputs; weights float32, one a row. A classifier's given constant is matched to the
fit's classes by the core (cluster/member_outlier_label.mojo) and arrives as the fit's one array block, int32 (class
column, code) pairs, one an output.

PREDICT writes int32 codes (classifier) or float32 values, rows x outputs; PREDICT_PROBA float64, each output's classes
in turn, and its query DUMMY_QUERY_LOG_PROBA their natural logarithms; PREDICT_STD zeros into dst and the predicted
values into `call.y`.

THE DRAWS of 'stratified' and 'uniform' are draw i of output j in the library's counter stream (randstreams/stream.mojo)
under random_state, so a row's draw does not depend on the call's other rows, and predict and predict_proba of one row
agree.

BLOCKS: SCALARS [outputs, the classes of every output together]; FAMILY the classifier's class shares, float64, output
after output, or the regressor's constant_, 1 x outputs; FAMILY+1 the class counts, int64 1 x outputs; FAMILY+2 the
constant's class codes, int32 1 x outputs (0 x 0 for another strategy). By name only: DUMMY_BLOCK_PRIOR class_prior_
(outputs x the largest class count, zeros after an output's own classes) and FAMILY+24 n_classes_per_output_ (Python's
None for one output).

The fitted state is OWNED here, in a process-wide store of fixed chunks (core/member_store.mojo)."""
from std.memory import bitcast
from checks.numerics import identical_log64, identical_mul64
from core.host_finite_scan import host_all_finite_f32
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from core.member_abi import (
    MemberCall, MemberMatrix, MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_NONE,
    MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_FIT, MEMBER_OP_PREDICT, MEMBER_OP_PREDICT_PROBA,
    MEMBER_OP_PREDICT_STD, MEMBER_OP_OUTPUTS, MEMBER_OP_EXPORT, MEMBER_OP_IMPORT,
    MEMBER_CAN_FIT, MEMBER_CAN_PREDICT, MEMBER_CAN_PREDICT_PROBA, MEMBER_CAN_PREDICT_STD, MEMBER_CAN_EXPORT,
    MEMBER_CAN_IMPORT, MEMBER_CAN_SAMPLE_WEIGHT, MEMBER_CAN_CLASSIFIER, MEMBER_CAN_MULTI_OUTPUT, MEMBER_GIL_FREE,
    MEMBER_X_AS_GIVEN, MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_BY_INDEX, MEMBER_IMPORT_DONE,
    MEMBER_FAMILY_QUERY, member_call_from_spans, member_unsupported,
)
from core.member_admit_words import member_value_error_finite
from core.member_family_dummy import (
    DUMMY_KIND_CLASSIFIER, DUMMY_STRATEGY_CONSTANT, DUMMY_WORD_CONSTANT, DUMMY_WORD_STRATEGY,
)
from core.member_store import MemberStore
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from randstreams.stream import rs_integer_at, rs_stream, rs_uniform_at
from x_prep.dummy_run import (
    DmD, DmF, DmI, dummy_class_weights, dummy_column_means, dummy_column_quantiles, dummy_drawn_class,
)

comptime _CHUNK = 256
comptime _INDEX_SPAN = 16777216

comptime DUMMY_KIND_REGRESSOR = 1
comptime DUMMY_CLASSIFIER_WORDS = 4
comptime DUMMY_REGRESSOR_WORDS = 6
comptime DUMMY_QUERY_LOG_PROBA = 1

comptime _PRIOR = 0
comptime _MOST_FREQUENT = 1
comptime _STRATIFIED = 2
comptime _UNIFORM = 3
comptime _MEAN = 0
comptime _MEDIAN = 1
comptime _QUANTILE = 2
comptime _CONSTANT = 3

comptime _BLOCK_VALUES = MEMBER_BLOCK_FAMILY
comptime _BLOCK_COUNTS = MEMBER_BLOCK_FAMILY + 1
comptime _BLOCK_CODES = MEMBER_BLOCK_FAMILY + 2
comptime DUMMY_BLOCK_PRIOR = MEMBER_BLOCK_FAMILY + 3
comptime DUMMY_BLOCK_CLASSES_PER_OUTPUT = MEMBER_BLOCK_FAMILY + 24

#: THE STREAM IDS of the draws: bits 48 .. 63 this family's tag, 40 .. 47 the strategy, 0 .. 39 the output
comptime _TAG: UInt64 = UInt64(0x646D) << 48


struct DummyMemberSlot(Copyable, Movable, Defaultable):
    var words: List[Float64]
    var fitted: Bool
    var scalars: List[Float64]
    # the classifier's class shares, output after output, or the regressor's constant_
    var values: List[Float64]
    var counts: List[Int64]
    var codes: List[Int32]
    # class_prior_'s matrix, made at its first read after a fit of several outputs
    var shown: List[Float64]

    def __init__(out self):
        self.words = List[Float64]()
        self.fitted = False
        self.scalars = List[Float64](length=2, fill=0.0)
        self.values = List[Float64]()
        self.counts = List[Int64]()
        self.codes = List[Int32]()
        self.shown = List[Float64]()

    def classifier(self) -> Bool:
        return self.words[0] == Float64(DUMMY_KIND_CLASSIFIER)

    def strategy(self) -> Int:
        return Int(self.words[DUMMY_WORD_STRATEGY])

    def outputs(self) -> Int:
        return Int(self.scalars[0])


comptime _STORE = MemberStore[DummyMemberSlot, "MojolearnDummyMemberStoreV1", 1, "DUMMY", _CHUNK, _INDEX_SPAN]
comptime _Slot = MutPointer[DummyMemberSlot, MutUntrackedOrigin]
comptime _Call = MutPointer[MemberCall, MutUntrackedOrigin]


def _name(classifier: Bool) -> String:
    return String("DummyClassifier") if classifier else String("DummyRegressor")


def _not_fitted(estimator: String) raises:
    raise Error("NotFittedError: This " + estimator + " instance is not fitted yet. Call 'fit' with appropriate "
        + "arguments before using this estimator.")


# ---------------------------------------------------------------- NEW


def _new(call: _Call) raises:
    var total = call[].param_count
    if total < 1 or not call[].params:
        raise Error("member ABI: a Dummy member takes its kind's parameter words")
    var source = DmD(unsafe_from_address=call[].params)
    if source[0] != Float64(DUMMY_KIND_CLASSIFIER) and source[0] != Float64(DUMMY_KIND_REGRESSOR):
        raise Error("member ABI: Dummy member kind " + String(source[0]) + " is not published")
    var classifier = source[0] == Float64(DUMMY_KIND_CLASSIFIER)
    var fixed = DUMMY_CLASSIFIER_WORDS if classifier else DUMMY_REGRESSOR_WORDS
    if total < fixed or (not classifier and source[3] == 2.0 and total != fixed + Int(source[2])):
        raise Error("member ABI: a " + _name(classifier) + " member takes " + String(fixed) + " parameter words and an "
            + "array constant's values")
    var state = DummyMemberSlot()
    state.words = List[Float64](capacity=total)
    for k in range(total):  # small-loop(the parameter words: a constant has one value an output)
        state.words.append(source[k])
    call[].state = _STORE.mint(state^)


# ---------------------------------------------------------------- FIT


def _checked_weights(call: _Call, rows: Int) raises -> Int:
    """The address of the fit's sample weights, 0 for none, with scikit-learn's `_check_sample_weight` refusals."""
    var w = call[].weights
    if not w.given():
        return 0
    if w.rows * max(w.cols, 1) != rows:
        raise Error("ValueError: sample_weight.shape == (" + String(w.rows * max(w.cols, 1)) + ",), expected ("
            + String(rows) + ",)!")
    if not w.dense_host(MEMBER_F32):
        raise Error("TypeError: a Dummy member reads sample_weight as a dense host float32 vector")
    var words = DmF(unsafe_from_address=w.data)
    if not host_all_finite_f32(words, rows):
        raise Error("ValueError: Input sample_weight contains NaN or infinity.")
    for i in range(rows):  # small-loop(it ends at the first weight that is not zero)
        if words[i] != Float32(0.0):
            return w.data
    raise Error("ValueError: Sample weights must contain at least one non-zero number.")


def _fit_classifier(slot: _Slot, call: _Call, rows: Int, outputs: Int, weights: Int) raises:
    var y = call[].y
    if not y.dense_host(MEMBER_I32):
        raise Error("TypeError: a DummyClassifier member reads y as the core's int32 class codes")
    if outputs > 1 and call[].class_counts == 0:
        raise Error("ValueError: a DummyClassifier member needs each output's class count")
    var counts = List[Int64](capacity=outputs)
    var shares = List[Float64]()
    for j in range(outputs):  # driver-loop: over the outputs, one parallel pass each
        var classes = call[].classes if outputs == 1 else MutPointer[Int, MutUntrackedOrigin](
            unsafe_from_address=call[].class_counts)[j]
        if classes < 1:
            raise Error("ValueError: a DummyClassifier member needs each output's class count")
        var held = dummy_class_weights(y.data, rows, outputs, j, classes, weights)
        var total = 0.0
        for c in range(classes):  # small-loop(one output's classes)
            total += held[c]
        if total == 0.0:
            raise Error("ValueError: the sample weights sum to zero: no class has a share")
        for c in range(classes):  # small-loop(one output's classes)
            shares.append(held[c] / total)
        counts.append(Int64(classes))
    var codes = List[Int32]()
    if slot[].strategy() == DUMMY_STRATEGY_CONSTANT:
        if call[].array_count != 1 or call[].arrays == 0:
            raise Error("member ABI: a DummyClassifier fit with a constant reads its (class column, code) pairs as the "
                + "fit's one array block")
        var pairs = DmI(unsafe_from_address=MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=call[].arrays)[0])
        for j in range(outputs):  # small-loop(the outputs)
            codes.append(pairs[2 * j])
    slot[].scalars[1] = Float64(len(shares))
    slot[].values = shares^
    slot[].counts = counts^
    slot[].codes = codes^
    slot[].shown = List[Float64]()


def _fit_regressor(slot: _Slot, call: _Call, rows: Int, outputs: Int, weights: Int) raises:
    var y = call[].y
    if not y.dense_host(MEMBER_F32):
        raise Error("TypeError: a DummyRegressor member reads y as a dense host float32 view")
    ref words = slot[].words
    var strategy = slot[].strategy()
    if strategy == _MEAN:
        slot[].values = dummy_column_means(y.data, rows, outputs, weights)
        return
    if strategy == _MEDIAN:
        slot[].values = dummy_column_quantiles(y.data, rows, outputs, weights, 0.5)
        return
    if strategy == _QUANTILE:
        if words[5] < 0.0:
            raise Error("ValueError: When using `strategy='quantile', you have to specify the desired quantile in the "
                + "range [0, 1].")
        # the rank as scikit-learn hands it on, a percentage taken back
        slot[].values = dummy_column_quantiles(y.data, rows, outputs, weights, identical_mul64(words[5], 100.0) / 100.0)
        return
    if words[3] == 0.0:
        raise Error("TypeError: Constant target value has to be specified when the constant strategy is used.")
    var given = 1 if words[3] == 1.0 else Int(words[2])
    if given != outputs:
        raise Error("ValueError: Constant target value should have shape (" + String(outputs) + ", 1).")
    var constant = List[Float64](capacity=outputs)
    for j in range(outputs):  # small-loop(the outputs)
        constant.append(words[4] if words[3] == 1.0 else words[DUMMY_REGRESSOR_WORDS + j])
    slot[].values = constant^


def _fit(slot: _Slot, call: _Call) raises:
    var classifier = slot[].classifier()
    var estimator = _name(classifier)
    if call[].row_index.rows > 0 or call[].fit_output != 0:
        raise Error("member ABI: a " + estimator + " member's fit takes whole rows and has no output")
    slot[].fitted = False
    var y = call[].y
    if not classifier and y.dense_host(MEMBER_F32) and not host_all_finite_f32(DmF(unsafe_from_address=y.data),
                                                                             y.rows * y.cols):
        raise Error(member_value_error_finite(estimator, "y"))
    var rows = y.rows
    if rows < 1:
        raise Error("ValueError: y must not be empty.")
    var outputs = max(y.cols, 1)
    if call[].x.rows != rows:
        raise Error("ValueError: Found input variables with inconsistent numbers of samples: ["
            + String(call[].x.rows) + ", " + String(rows) + "]")
    var weights = _checked_weights(call, rows)
    if classifier:
        if slot[].strategy() == DUMMY_STRATEGY_CONSTANT and slot[].words[DUMMY_WORD_CONSTANT] == 0.0:
            raise Error("ValueError: Constant target value has to be specified when the constant strategy is used.")
        _fit_classifier(slot, call, rows, outputs, weights)
    else:
        _fit_regressor(slot, call, rows, outputs, weights)
    slot[].scalars[0] = Float64(outputs)
    slot[].fitted = True


# ---------------------------------------------------------------- the answers


def _answer(m: MemberMatrix, rows: Int, cols: Int, estimator: String, what: String) raises:
    """The caller's array for an answer of rows x cols, a dense host view."""
    if m.data == 0 or m.home != 0 or m.stride != m.cols or m.offset != 0 or m.rows != rows or m.cols != cols:
        raise Error("ValueError: the " + estimator + " " + what + " buffer is a dense host view of " + String(rows)
            + " x " + String(cols))


def _repeat[T: DType](row: List[Float64], dst: Int, rows: Int):
    """`row` written into each of the `rows` rows at `dst`, cast to T. One task a chunk of rows."""
    var width = len(row)
    var values = List[Scalar[T]](capacity=width)
    for k in range(width):  # small-loop(one row)
        values.append(row[k].cast[T]())
    var tasks = max(host_predict_task_count_work(rows, rows * width), 1)
    var chunk = host_predict_chunk(rows, tasks)
    var vp = MutPointer[Scalar[T], MutUntrackedOrigin](unsafe_from_address=Int(values.unsafe_ptr()))
    var op = MutPointer[Scalar[T], MutUntrackedOrigin](unsafe_from_address=dst)

    def fill(t: Int) {imm vp, imm op, imm rows, imm width, imm chunk}:
        for i in range(t * chunk, min((t + 1) * chunk, rows)):  # native data loop (this task's rows)
            for k in range(width):  # native data loop (one row)
                op[i * width + k] = vp[k]

    host_parallelize(fill, tasks)
    _ = len(values)


def _most_frequent(shares: List[Float64], first: Int, classes: Int) -> Int:
    """numpy.argmax of one output's shares: the first of the largest."""
    var best = 0
    for c in range(1, classes):  # small-loop(one output's classes)
        if shares[first + c] > shares[first + best]:
            best = c
    return best


def _predict_codes(slot: _Slot, dst: Int, rows: Int) raises:
    """The predicted class code of every output of every row, int32."""
    var strategy = slot[].strategy()
    var outputs = slot[].outputs()
    if strategy != _STRATIFIED and strategy != _UNIFORM:
        var row = List[Float64](capacity=outputs)
        var first = 0
        for j in range(outputs):  # small-loop(the outputs)
            var classes = Int(slot[].counts[j])
            row.append(Float64(slot[].codes[j]) if strategy == DUMMY_STRATEGY_CONSTANT else Float64(
                _most_frequent(slot[].values, first, classes)))
            first += classes
        _repeat[DType.int32](row, dst, rows)
        return
    var seed = UInt64(slot[].words[3])
    var op = DmI(unsafe_from_address=dst)
    var tasks = max(host_predict_task_count_work(rows, rows), 1)
    var chunk = host_predict_chunk(rows, tasks)
    var uniform = strategy == _UNIFORM
    var first = 0
    for j in range(outputs):  # driver-loop: over the outputs, one parallel pass each
        var classes = Int(slot[].counts[j])
        var stream = rs_stream(seed, _TAG | (UInt64(strategy) << 40) | UInt64(j))
        var shares = DmD(unsafe_from_address=Int(slot[].values.unsafe_ptr())) + first

        def draw(t: Int) {imm op, imm shares, imm stream, imm rows, imm outputs, imm classes, imm chunk, imm uniform,
                          imm j}:
            for i in range(t * chunk, min((t + 1) * chunk, rows)):  # native data loop (this task's rows)
                op[i * outputs + j] = Int32(rs_integer_at(stream, UInt64(i), 0, UInt64(classes))) if uniform else Int32(
                    dummy_drawn_class(shares, classes, rs_uniform_at(stream, UInt64(i), Float32(0.0), Float32(1.0))))

        host_parallelize(draw, tasks)
        first += classes


def _log_share(share: Float64) -> Float64:
    """numpy.log of a probability: -inf for 0, its bits written so."""
    if share <= 0.0:
        return bitcast[DType.float64](UInt64(0xFFF0000000000000))
    return identical_log64(share)


def _drawn_rows[T: DType](slot: _Slot, dst: Int, rows: Int, logs: Bool) raises:
    """predict_proba of 'stratified': each output's drawn class 1 and its others 0, or their logarithms."""
    var outputs = slot[].outputs()
    var total = len(slot[].values)
    var held = List[Int32](length=rows * outputs, fill=Int32(0))
    _predict_codes(slot, Int(held.unsafe_ptr()), rows)
    var hp = DmI(unsafe_from_address=Int(held.unsafe_ptr()))
    var cp = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(slot[].counts.unsafe_ptr()))
    var op = MutPointer[Scalar[T], MutUntrackedOrigin](unsafe_from_address=dst)
    var on = Float64(0.0 if logs else 1.0).cast[T]()
    var none: Float64 = 0.0
    var off = (_log_share(none) if logs else none).cast[T]()
    var tasks = max(host_predict_task_count_work(rows, rows * total), 1)
    var chunk = host_predict_chunk(rows, tasks)

    def mark(t: Int) {imm hp, imm cp, imm op, imm on, imm off, imm rows, imm outputs, imm total, imm chunk}:
        for i in range(t * chunk, min((t + 1) * chunk, rows)):  # native data loop (this task's rows)
            for k in range(total):  # native data loop (one row's classes)
                op[i * total + k] = off
            var first = 0
            for j in range(outputs):  # native data loop (one row's outputs)
                op[i * total + first + Int(hp[i * outputs + j])] = on
                first += Int(cp[j])

    host_parallelize(mark, tasks)
    _ = len(held)


def _predict_proba[T: DType](slot: _Slot, dst: Int, rows: Int, logs: Bool) raises:
    var strategy = slot[].strategy()
    if strategy == _STRATIFIED:
        _drawn_rows[T](slot, dst, rows, logs)
        return
    var row = List[Float64](capacity=len(slot[].values))
    var first = 0
    for j in range(slot[].outputs()):  # small-loop(the outputs)
        var classes = Int(slot[].counts[j])
        var chosen = -1
        if strategy == _MOST_FREQUENT:
            chosen = _most_frequent(slot[].values, first, classes)
        elif strategy == DUMMY_STRATEGY_CONSTANT:
            chosen = Int(slot[].codes[j])
        for c in range(classes):  # small-loop(one output's classes)
            var share = slot[].values[first + c]
            if strategy == _UNIFORM:
                share = 1.0 / Float64(classes)
            elif strategy != _PRIOR:
                share = 1.0 if c == chosen else 0.0
            row.append(_log_share(share) if logs else share)
        first += classes
    _repeat[T](row, dst, rows)


def _predict(slot: _Slot, call: _Call, operation: Int) raises:
    var classifier = slot[].classifier()
    var estimator = _name(classifier)
    if (operation == MEMBER_OP_PREDICT_PROBA and not classifier) or (operation == MEMBER_OP_PREDICT_STD and classifier):
        member_unsupported(estimator, operation)
    if not slot[].fitted:
        _not_fitted(estimator)
    var query = (call[].flags & MEMBER_FAMILY_QUERY) != 0
    var logs = operation == MEMBER_OP_PREDICT_PROBA and query and call[].block == DUMMY_QUERY_LOG_PROBA
    if query and not logs:
        raise Error("member ABI: a " + estimator + " member has no query " + String(call[].block))
    var rows = call[].x.rows
    var dst = call[].dst
    if operation == MEMBER_OP_PREDICT_PROBA:
        _answer(dst, rows, len(slot[].values), estimator, "predict_proba")
        if dst.dtype == MEMBER_F64:
            _predict_proba[DType.float64](slot, dst.data, rows, logs)
        elif dst.dtype == MEMBER_F32:
            _predict_proba[DType.float32](slot, dst.data, rows, logs)
        else:
            raise Error("TypeError: a DummyClassifier member writes its probabilities as float64 or float32")
        return
    var outputs = slot[].outputs()
    _answer(dst, rows, outputs, estimator, "predict")
    if classifier:
        if dst.dtype != MEMBER_I32:
            raise Error("TypeError: a DummyClassifier member writes its class codes as int32")
        _predict_codes(slot, dst.data, rows)
        return
    if dst.dtype != MEMBER_F32:
        raise Error("TypeError: a DummyRegressor member writes its predictions as float32")
    if operation == MEMBER_OP_PREDICT:
        _repeat[DType.float32](slot[].values, dst.data, rows)
        return
    _repeat[DType.float32](List[Float64](length=outputs, fill=0.0), dst.data, rows)
    if call[].y.data != 0:
        _answer(call[].y, rows, outputs, estimator, "predict_std mean")
        if call[].y.dtype != MEMBER_F32:
            raise Error("TypeError: a DummyRegressor member writes its predictions as float32")
        _repeat[DType.float32](slot[].values, call[].y.data, rows)


# ---------------------------------------------------------------- EXPORT / IMPORT / OUTPUTS


def _export(slot: _Slot, call: _Call) raises:
    var classifier = slot[].classifier()
    var estimator = _name(classifier)
    if not slot[].fitted:
        _not_fitted(estimator)
    var blocks = 4 if classifier else 2  # by index: SCALARS, then the kind's fitted blocks
    var block = call[].block
    var outputs = slot[].outputs()
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        if block < 0 or block >= blocks:
            raise Error("member ABI: a " + estimator + " member has no fitted block index " + String(block))
        block = MEMBER_BLOCK_SCALARS if block == 0 else MEMBER_BLOCK_FAMILY + block - 1
    if block == MEMBER_BLOCK_SCALARS:
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, 2, MEMBER_F64)
    elif block == _BLOCK_VALUES:
        call[].dst = MemberMatrix(Int(slot[].values.unsafe_ptr()), 1, len(slot[].values), MEMBER_F64)
    elif classifier and block == _BLOCK_COUNTS:
        call[].dst = MemberMatrix(Int(slot[].counts.unsafe_ptr()), 1, outputs, MEMBER_I64)
    elif classifier and block == _BLOCK_CODES:
        var held = len(slot[].codes)
        call[].dst = MemberMatrix(Int(slot[].codes.unsafe_ptr()) if held > 0 else 0, 1 if held > 0 else 0, held,
                                  MEMBER_I32)
    elif classifier and block == DUMMY_BLOCK_CLASSES_PER_OUTPUT:
        if outputs == 1:
            call[].dst = MemberMatrix(0, 0, 0, MEMBER_NONE)
        else:
            call[].dst = MemberMatrix(Int(slot[].counts.unsafe_ptr()), 1, outputs, MEMBER_I64)
    elif classifier and block == DUMMY_BLOCK_PRIOR:
        if outputs == 1:
            call[].dst = MemberMatrix(Int(slot[].values.unsafe_ptr()), 1, len(slot[].values), MEMBER_F64)
        else:
            var width = 0
            for j in range(outputs):  # small-loop(the outputs)
                width = max(width, Int(slot[].counts[j]))
            if len(slot[].shown) == 0:
                slot[].shown = List[Float64](length=outputs * width, fill=0.0)
                var first = 0
                for j in range(outputs):  # small-loop(the outputs)
                    for c in range(Int(slot[].counts[j])):  # small-loop(one output's classes)
                        slot[].shown[j * width + c] = slot[].values[first + c]
                    first += Int(slot[].counts[j])
            call[].dst = MemberMatrix(Int(slot[].shown.unsafe_ptr()), outputs, width, MEMBER_F64)
    else:
        raise Error("member ABI: a " + estimator + " member has no fitted block " + String(block))
    call[].block = block
    call[].out_cols = blocks


def _state_whole(slot: _Slot, call: _Call) -> Bool:
    """The blocks of a loaded state against each other and against the classes the file names."""
    var outputs = slot[].outputs()
    if outputs < 1:
        return False
    if not slot[].classifier():
        return len(slot[].values) == outputs
    if len(slot[].counts) != outputs or Int(slot[].scalars[1]) != len(slot[].values):
        return False
    var constant = slot[].strategy() == DUMMY_STRATEGY_CONSTANT
    if len(slot[].codes) != (outputs if constant else 0):
        return False
    var total = 0
    for j in range(outputs):  # small-loop(the outputs)
        var classes = Int(slot[].counts[j])
        if classes < 1 or classes > len(slot[].values) - total:
            return False
        if constant and (slot[].codes[j] < 0 or Int(slot[].codes[j]) >= classes):
            return False
        if outputs == 1 and call[].classes > 0 and call[].classes != classes:
            return False
        if outputs > 1 and call[].class_counts != 0 and MutPointer[Int, MutUntrackedOrigin](
                unsafe_from_address=call[].class_counts)[j] != classes:
            return False
        total += classes
    return total == len(slot[].values)


def _import(slot: _Slot, call: _Call) raises:
    """The fitted state from its saved blocks; the last (MEMBER_IMPORT_DONE) checks them against each other."""
    var classifier = slot[].classifier()
    var estimator = _name(classifier)
    var block = call[].block
    var x = call[].x
    var size = x.rows * x.cols
    slot[].fitted = False
    if block == MEMBER_BLOCK_SCALARS:
        if not x.dense_host(MEMBER_F64) or size != 2:
            raise Error("member ABI: the " + estimator + " scalars block is 2 host float64 words")
        var given = DmD(unsafe_from_address=x.data)
        slot[].scalars[0] = given[0]
        slot[].scalars[1] = given[1]
        slot[].codes = List[Int32]()
        slot[].shown = List[Float64]()
    elif block == _BLOCK_VALUES:
        if not x.dense_host(MEMBER_F64):
            raise Error("TypeError: a " + estimator + " member reads its fitted values as a dense host float64 view")
        var given = DmD(unsafe_from_address=x.data)
        slot[].values = List[Float64](capacity=size)
        for k in range(size):  # small-loop(the classes, or the outputs)
            slot[].values.append(given[k])
    elif classifier and block == _BLOCK_COUNTS:
        if not x.dense_host(MEMBER_I64):
            raise Error("TypeError: a " + estimator + " member reads its class counts as a dense host int64 view")
        var given = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=x.data)
        slot[].counts = List[Int64](capacity=size)
        for k in range(size):  # small-loop(the outputs)
            slot[].counts.append(given[k])
    elif classifier and block == _BLOCK_CODES:
        slot[].codes = List[Int32]()
        if size > 0:
            if not x.dense_host(MEMBER_I32):
                raise Error("TypeError: a " + estimator + " member reads its constant's codes as a dense host int32 view")
            var given = DmI(unsafe_from_address=x.data)
            for k in range(size):  # small-loop(the outputs)
                slot[].codes.append(given[k])
    elif block != 0 or (call[].flags & MEMBER_IMPORT_DONE) == 0:
        raise Error("member ABI: a " + estimator + " member has no fitted block " + String(block))
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return
    if not _state_whole(slot, call):
        raise Error("member ABI: a fitted " + estimator + " state needs its scalars and its fitted blocks, of the "
            + "fitted sizes")
    slot[].fitted = True


def _outputs(call: _Call) raises:
    """The columns and dtype of predict, predict_proba and predict_std: the fitted outputs and classes, or before a fit
    those of the coming one (one output, `call.classes`)."""
    var classifier = True
    var outputs = max(call[].y.cols, 1)
    var classes = call[].classes
    if call[].state != 0:
        var slot = _Slot(unsafe_from_address=_STORE.lookup(call[].state))
        classifier = slot[].classifier()
        if slot[].fitted:
            outputs = slot[].outputs()
            classes = len(slot[].values)
    elif call[].params and call[].param_count >= 1:
        classifier = DmD(unsafe_from_address=call[].params)[0] == Float64(DUMMY_KIND_CLASSIFIER)
    var asked = call[].flags & 255
    if asked == MEMBER_OP_PREDICT:
        call[].out_cols = outputs
        call[].out_dtype = MEMBER_I32 if classifier else MEMBER_F32
    elif asked == MEMBER_OP_PREDICT_PROBA and classifier:
        call[].out_cols = classes
        call[].out_dtype = MEMBER_F64
    elif asked == MEMBER_OP_PREDICT_STD and not classifier:
        call[].out_cols = outputs
        call[].out_dtype = MEMBER_F32
    else:
        member_unsupported(_name(classifier), asked)


# ---------------------------------------------------------------- the entry

#: MEMBER_GIL_FREE: no member operation touches CPython; the store has its lock, the runs reach only per-call words
comptime _CAN_BOTH = (MEMBER_CAN_FIT | MEMBER_CAN_PREDICT | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT
                      | MEMBER_CAN_SAMPLE_WEIGHT | MEMBER_CAN_MULTI_OUTPUT | MEMBER_X_AS_GIVEN | MEMBER_GIL_FREE)
comptime _CAN_CLASSIFIER = _CAN_BOTH | MEMBER_CAN_PREDICT_PROBA | MEMBER_CAN_CLASSIFIER
comptime _CAN_REGRESSOR = _CAN_BOTH | MEMBER_CAN_PREDICT_STD


def _dummy_member(operation: Int, address: Int) raises -> Int:
    var call = _Call(unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        if call[].state == 0:
            return _CAN_CLASSIFIER | _CAN_REGRESSOR
        return _CAN_CLASSIFIER if _Slot(
            unsafe_from_address=_STORE.lookup(call[].state))[].classifier() else _CAN_REGRESSOR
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
    if operation == MEMBER_OP_FIT:
        _fit(slot, call)
    elif (operation == MEMBER_OP_PREDICT or operation == MEMBER_OP_PREDICT_PROBA
            or operation == MEMBER_OP_PREDICT_STD):
        _predict(slot, call, operation)
    elif operation == MEMBER_OP_EXPORT:
        _export(slot, call)
    elif operation == MEMBER_OP_IMPORT:
        _import(slot, call)
    else:
        member_unsupported(_name(slot[].classifier()), operation)
    return 0


def dummy_member_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of the DUMMY family (schema `MEMBER_ABI`), one body on every column."""
    try:
        var word = _dummy_member(operation, member_call_from_spans(operation, aa, na, np, nf))
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
