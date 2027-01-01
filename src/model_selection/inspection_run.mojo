# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE INSPECTION FUNCTIONS (lane w550-a7, 2026-12-20; briefs-20261220b/w523-result.md A7): scikit-learn 1.9.1's
`inspection.permutation_importance` (sklearn/inspection/_permutation_importance.py) and
`inspection.partial_dependence` (sklearn/inspection/_partial_dependence.py) over a FITTED estimator
given as a state handle. Operations 6 and 7 of the cross-validation tools' entry `mojolearn.msel.cv.v1`
(model_selection/msel_cv_entry.mojo `msel_cv_entry_v1` reads nothing of them but the operation: the request words
below are read here).

ONE BODY: nothing here predicts or scores. The estimator answers through the C library's own named call
(core/member_host_door.mojo `member_host_call_result`, its kernels on its device), the scorer is the scorer function's
(model_selection/msel_scorer_call.mojo `msel_scorer_prepare` / `msel_scorer_answer` / `msel_scorer_value_of`: the
search's one metric body), the estimator's own score is the C library's (`member_host_apply`), the grid's quantiles
are scipy's mquantiles and numpy's linspace in their operation order (ensemble/meta_more_run.mojo `linspace`, one body
with TunedThresholdClassifierCV's). The independent units are BATCHED: every (column, repeat) of permutation_importance
and every grid point of partial_dependence is a block of rows, and the blocks of a batch (at most 2**24 float32 words)
go to the estimator as ONE call; the blocks are built and averaged over the host's cores.

permutation_importance REQUEST (descriptor; the table's layout): addresses 0 X (float32 n x d), 1 y (as given, dtype at
int 3), 2 sample_weight (float32 n; 0 none), 3 scoring's UTF-8 bytes; ints 0 n, 1 d, 3 y's dtype, 5 the estimator's
handle, 7 scoring's handle (a make_scorer specification; 0 none), 8 scoring's text bytes, 9 / 10 n_jobs, 18 n_repeats,
19 / 20 random_state, 21 / 22 max_samples as an int (22: given as an int), 25 y's columns; float 0 max_samples as a
fraction. RESULT: importances_mean (d), importances_std (d), importances (d x n_repeats), float64.

partial_dependence REQUEST: addresses 0 X, 2 sample_weight, 3 custom_values (JSON text, bytes int 9), 4 percentiles
(two float64 words, count int 15), 5 features (JSON text, or one bare name; bytes int 16), 6 categorical_features (JSON
text, bytes int 17), 7 feature_names (texts joined by the unit separator; bytes int 7, count int 8): the four are read by
model_selection/inspection_features.mojo; ints 0 n, 1 d, 5 the estimator, 11 response_method (0 'auto', 1
'predict_proba', 2 'decision_function'), 12 method (0 'auto', 1 'brute', 2 'recursion'), 13 kind (0 'average', 1
'individual', 2 'both'), 18 grid_resolution. RESULT: grid_values (a list: one float64 array per feature),
average (n_outputs x the grid's extents) and / or individual (n_outputs x n_samples x the grid's extents).

THE DRAWS (random_state, `seed_of_none`'s fixed sampler group for None: the same draws at every call): the rows of
max_samples and each repeat's permutation are RandomStream's permutations (ensemble/meta_more_run.mojo
`stream_permutation`, the one permutation body): Mojolearn's own stream, the same values on the CPU and every GPU for
one seed; it does not reproduce NumPy's numbers, so the importances differ from scikit-learn's for the same seed.
method='recursion' (audit w707a), and 'auto' where scikit-learn picks it: the trees' weighted traversal
(model_selection/inspection_recursion.mojo), which reads the fitted trees and predicts no row.

WHERE: every prediction and score is the estimator's and the metric's own, on their device. THE ARRAY WORK (lane w830) runs
there too, one body with the host column (x_prep/inspection_device.mojo): X is uploaded once into a slot of the hand-off
store (core/member_device_io.mojo), or copied into it device to device when it was lent there (int 14, lane w911);
the shuffled row numbers come from the counter stream in a kernel; the copies of X with columns replaced are made slot to slot and handed to the estimator as they are, so X is never read back; a grid's
column is sorted there; the averages over the rows and method='recursion''s walk of the trees are kernels. A method
that takes host words (no MEMBER_DEVICE_X_PREDICT: core/member_abi.mojo) is handed the same copies read back once a
batch (lane w833): one bus crossing, no array work on the CPU. Every estimator of these functions reads the slots (lane
w839) but a meta-estimator or a conformal wrapper around a model placed on the CPU. method='recursion' takes the mean leaf value under each
node on the host (a pass over the model's nodes, each after its children), which a GPU library says in a notice
(core/host_ran.mojo).

CARE: once per call; nothing kept. SECOND BINARY: the C library only (it reads the C state table).
"""
from std.math import isnan
from std.memory import bitcast, unsafe_memcpy
from std.builtin.sort import sort
from core.d64_words import dsqrt64
from checks.numerics import identical_mul64
from core.host_parallel import host_parallelize
from core.host_ran import HOST_RAN_REPORTS, host_ran_text
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_USER
from core.result_array import result_notices_append
from core.seed_none import seed_of_none, SEED_NONE_SAMPLER
from core.fn_words import fn_given, fn_word_int
from core.fn_entry_kit import fn_text, field_bytes, field_vector, field_matrix
from core.result_store import ResultArray, ResultNesting, result_field_free, result_mint
from core.abi.abi_core import (
    MemberCall, MemberMatrix, MEMBER_OP_PREDICT, MEMBER_OP_PREDICT_PROBA, MEMBER_OP_DECISION, MEMBER_OP_SCORE,
    MEMBER_OP_EXPORT, MEMBER_BLOCK_SCALARS, MEMBER_FAMILY_QUERY, member_call,
)
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64, member_dtype_bytes
from core.member_convert import member_convert
from core.member_labels_types import MEMBER_LABELS_TEXT
from core.member_state_entry import MemberStatePtr, member_state_find
from core.member_schema_cache import schema_estimator_ref
from core.member_schema_run import schema_method_find
from core.member_schema_text import schema_text_str
from core.member_schema_types import (
    SchemaValue, SCHEMA_ESTIMATOR_CLASSIFIER, SCHEMA_ESTIMATOR_REGRESSOR, SCHEMA_SCORE_ACCURACY, SCHEMA_SCORE_R2,
    SCHEMA_SCORE_R2_WEIGHTED, SCHEMA_VALUE_NONE, SCHEMA_VALUE_TEXT,
)
from core.abi.abi_residency import MEMBER_DEVICE_X_QUERY
from core.abi.abi_given import MEMBER_ROWS_TOGETHER
from core.member_families import MEMBER_FAMILY_GBDT, MEMBER_FAMILY_NN_SEQUENTIAL
from model_selection.inspection_recursion import (
    RECURSION_TYPES, recursion_average, recursion_prepare, recursion_serves, recursion_trees,
)
from model_selection.inspection_features import InspectionFeatures, inspection_feature_names, inspection_features
from core.host_door_api import member_host_call_result, member_host_apply
from core.member_host_make import member_host_mask
from model_selection.msel_scorer_call import (
    MselScorerPrepared, msel_scorer_prepare, msel_scorer_answer, msel_scorer_value_of, msel_scorer_predicted,
    msel_scorer_texts, msel_scorer_notices,
)
from model_selection.msel_scorer_text import MselTextLabels
from ensemble.meta_more_run import linspace, isclose, mquantile, mquantile_between, mquantile_place
# audit w550-a7a: the draws are RandomStream's one permutation body (was a second sort-by-uniform permutation here)
from ensemble.meta_more_run import stream_permutation, MORE_STREAM_ROWS, MORE_STREAM_REPEAT
from randstreams.stream import rs_permutation_chain, rs_permutation_half
# lane w830: the array work, on the device or its host twin
from core.device_lent import lent_home, lent_home_counted
from core.xp_dev_inspection import AVERAGES_F32_THERE, AVERAGES_F64_THERE
from core.device_route import DeviceRoute
from core.device_write import DEVICE_ARRAY_BIT, on_device
from core.member_predict_dst import MemberLeft  # lane w1143: the drawn rows of a y in a slot
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from core.io.io_core import (
    MemberHandoff, member_device_x, member_handoff_finite, member_handoff_free, member_handoff_input,
    member_handoff_new, member_word_view, member_x_word, member_handoff_read_view, member_handoff_route,
)
from core.io.io_lent import MemberLent
from core.io.io_inspection import (
    member_device_averages, member_handoff_part, member_handoff_replaced, member_handoff_shuffles,
    member_handoff_sorted,
)
from core.io.io_fit_output import member_handoff_adopt
from core.io.io_columns import member_handoff_rows
from core.replaced_blocks import replaced_blocks_host
from core.row_averages import row_averages_host

comptime _IntP = MutPointer[Int, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]

#: the int of X's dtype word, in both operations' requests (lane w911: its device bit, core/device_write.mojo
#: `on_device`, says X lies in device memory)
comptime INSPECTION_X_DTYPE = 14

#: the most float32 words one batch of blocks holds (64 MB): the blocks of a batch are one estimator call
comptime _BATCH_WORDS = 1 << 24


def _host_ran(mut fields: List[ResultArray], name: String, part: String, why: String):
    """On a GPU library, the call's notice that `part` ran on the CPU (module note); nothing on the CPU library."""
    comptime if HOST_RAN_REPORTS:
        var texts: List[String] = [host_ran_text(name, part, why)]
        var kinds: List[Int] = [MEMBER_NOTICE_CATEGORY_USER]
        result_notices_append(fields, texts, kinds)


def _seed(q: _IntP) raises -> UInt64:
    """random_state: the int as given (a negative one refused), None the fixed seed of `seed_of_none`'s sampler
    group (the same importances at every call; scikit-learn draws anew)."""
    if fn_given(q, 20):
        if fn_word_int(q, 19) < 0:
            raise Error("ValueError: random_state must be None or a non-negative native integer")
        return UInt64(fn_word_int(q, 19))
    return seed_of_none(SEED_NONE_SAMPLER, String(""))


def _gather_f32_rows(src: Int, rows: List[Int32], width: Int) -> List[Float32]:
    """The listed rows of a float32 row-major block (`width` words each), over the host's cores."""
    var m = len(rows)
    var dst = List[Float32](length=max(m * width, 1), fill=0.0)
    var dst_at = Int(dst.unsafe_ptr())
    var rows_at = Int(rows.unsafe_ptr())

    def task(i: Int) {imm src, imm dst_at, imm rows_at, imm width}:
        var r = Int(_I32P(unsafe_from_address=rows_at)[unsafe_offset=i])
        var a = _F32P(unsafe_from_address=src)
        var b = _F32P(unsafe_from_address=dst_at)
        for c in range(width):  # native data loop (one row's words)
            b[unsafe_offset=i * width + c] = a[unsafe_offset=r * width + c]

    if m > 0:
        host_parallelize(task, m, 2 * m * width)  # a row: width words moved
    return dst^


def _vector(name: String, values: List[Float64]) -> ResultArray:
    var data = field_bytes(len(values), MEMBER_F64)
    var dst = _F64P(unsafe_from_address=Int(data.unsafe_ptr()))
    for i in range(len(values)):  # driver-loop: over one field's values (once per call)
        dst[unsafe_offset=i] = values[i]
    return field_vector(name, MEMBER_F64, len(values), data^)


def _shaped(name: String, values: List[Float64], shape: List[Int]) -> ResultArray:
    """A float64 field of `shape` (rank 1 .. 8; row-major `values`)."""
    var data = field_bytes(len(values), MEMBER_F64)
    var dst = _F64P(unsafe_from_address=Int(data.unsafe_ptr()))
    for i in range(len(values)):  # driver-loop: over one field's values (once per call)
        dst[unsafe_offset=i] = values[i]
    var rank = len(shape)
    if rank == 1:
        return field_vector(name, MEMBER_F64, shape[0], data^)
    var cols = 1
    for k in range(1, rank):  # small-loop(the field's extents)
        cols *= shape[k]
    if rank == 2:
        return field_matrix(name, MEMBER_F64, shape[0], cols, data^)
    var field = ResultArray(name.copy(), MEMBER_F64, rank, shape[0], cols, data^)
    field.shape = shape.copy()
    return field^


# ---------------------------------------------------------------- 6 permutation_importance


def inspection_permutation_importance(a: _IntP, q: _IntP, f: _F64P) raises -> Int:
    """`permutation_importance(estimator, X, y, *, scoring=None, n_repeats=5, n_jobs=None, random_state=None,
    sample_weight=None, max_samples=1.0)` (module note): the baseline score, then per column and repeat the score with
    that column's rows permuted (each repeat's permutation applied to the previous one, the same for every column, as
    scikit-learn's one seed per column), importances = baseline - score. Returns the RESULT handle."""
    var x = a[unsafe_offset=0]
    var n = q[unsafe_offset=0]
    var d = q[unsafe_offset=1]
    var y = a[unsafe_offset=1]
    if y == 0:
        raise Error("TypeError: permutation_importance() missing 1 required positional argument: 'y'")
    var y_dtype = q[unsafe_offset=3] & ~DEVICE_ARRAY_BIT
    var y_lent = on_device(q[unsafe_offset=3])  # (lane w1143: float32 words in device memory)
    var y_cols = max(q[unsafe_offset=25], 1)
    if (y_dtype & 255) == MEMBER_LABELS_TEXT:
        y_cols = 1  # (texts are one label a row: their second extent is their bytes)
    var weights = a[unsafe_offset=2]
    var estimator = q[unsafe_offset=5]
    if estimator == 0:
        raise Error("TypeError: permutation_importance(): estimator is a Mojolearn estimator (a state handle of this "
                    + "library)")
    var repeats = q[unsafe_offset=18]
    if repeats < 1:
        raise Error("InvalidParameterError: The 'n_repeats' parameter of permutation_importance must be an int in the "
                    + "range [1, inf). Got " + String(repeats) + " instead.")
    var m = n
    if fn_given(q, 22):
        var v = fn_word_int(q, 21)
        if v < 1:
            raise Error("InvalidParameterError: The 'max_samples' parameter of permutation_importance must be an int in "
                        + "the range [1, inf) or a float in the range (0.0, 1.0]. Got " + String(v) + " instead.")
        if v > n:
            raise Error("ValueError: max_samples must be <= n_samples")
        m = v
    else:
        var frac = f[unsafe_offset=0]
        if not (frac > 0.0 and frac <= 1.0):
            raise Error("InvalidParameterError: The 'max_samples' parameter of permutation_importance must be an int in "
                        + "the range [1, inf) or a float in the range (0.0, 1.0]. Got " + String(frac) + " instead.")
        m = Int(identical_mul64(frac, Float64(n)))
    if m < 1:
        raise Error("ValueError: permutation_importance: max_samples gives no row of the " + String(n) + " samples")
    var seed = _seed(q)
    var entry = member_state_find(estimator)
    # THE SCORER: a name or a make_scorer specification, or (None) the estimator's own score: through the scorer
    # function's body when that score is accuracy or R^2 (a batch of blocks is one estimator call), else its score
    # call per block
    var named = String("")
    var handle = q[unsafe_offset=7]
    if handle == 0 and q[unsafe_offset=8] > 0:
        named = fn_text(a[unsafe_offset=3], q[unsafe_offset=8])
    elif handle == 0:
        if entry[].record.score == SCHEMA_SCORE_ACCURACY:
            named = String("accuracy")
        elif entry[].record.score == SCHEMA_SCORE_R2 or entry[].record.score == SCHEMA_SCORE_R2_WEIGHTED:
            named = String("r2")
    var own = handle == 0 and named.byte_length() == 0
    var copies = _Copies(entry[].plan.route, x, n, d, on_device(q[unsafe_offset=INSPECTION_X_DTYPE]))
    var importances = List[Float64]()
    var notices = List[Float64]()  # the scorer's warnings, of the baseline and of every copy
    # A y LENT ON THE DEVICE (lane w1143): a scorer's metrics read it in one slot. It comes home, once and counted, for the
    # estimator's own score of another kind, whose method reads host words, for an estimator on the CPU, and for a y with a NaN
    # or an infinity, which the metric refuses in its words. One Bool test for a host y
    var y_there = List[MemberLent]()
    var y_home = List[Float32]()
    if y_lent:
        if not own and copies.device:
            y_there.append(MemberLent(copies.route, y, n, y_cols))
            if member_handoff_finite(copies.route, y_there[0].slot.view()):
                y = member_x_word(y_there[0].slot.view())
        if y > 0:
            y_home = lent_home(y, n * y_cols)
            y = Int(y_home.unsafe_ptr())
    try:
        if own:
            importances = _own_importances(copies, entry, seed, m, repeats, y, y_dtype, y_cols, weights)
        else:
            importances = _scorer_importances(copies, estimator, handle, named, seed, m, repeats, y, y_dtype, y_cols,
                                              weights, notices)
    finally:
        copies.release()
    _ = len(y_there)  # (y's words, read through `y` above)
    _ = len(y_home)
    var means = List[Float64](capacity=d)
    var stds = List[Float64](capacity=d)
    for c in range(d):  # driver-loop: over the columns (their repeats' mean and population standard deviation)
        var total = Float64(0.0)
        for r in range(repeats):  # small-loop(the repeats, in order)
            total += importances[c * repeats + r]
        var mean = total / Float64(repeats)
        var spread = Float64(0.0)
        for r in range(repeats):  # small-loop(the repeats, in order)
            var dev = importances[c * repeats + r] - mean
            spread += identical_mul64(dev, dev)
        means.append(mean)
        stds.append(dsqrt64(spread / Float64(repeats)))
    var fields = List[ResultArray]()
    fields.append(_vector(String("importances_mean"), means))
    fields.append(_vector(String("importances_std"), stds))
    var block_data = field_bytes(d * repeats, MEMBER_F64)
    var bd = _F64P(unsafe_from_address=Int(block_data.unsafe_ptr()))
    for i in range(d * repeats):  # driver-loop: over the importances (columns x repeats)
        bd[unsafe_offset=i] = importances[i]
    fields.append(field_matrix(String("importances"), MEMBER_F64, d, repeats, block_data^))
    msel_scorer_notices(fields, notices, handle)
    return result_mint(-1, fields^)


def _rows_of(src: Int, rows: List[Int32], width: Int) -> List[UInt8]:
    """The listed rows of a block of `width` bytes a row (y in its own dtype)."""
    var m = len(rows)
    var dst = List[UInt8](length=max(m * width, 1), fill=UInt8(0))
    var given = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=src)
    for i in range(m):  # native data loop (the drawn rows)
        var from_row = Int(rows[i]) * width
        for b in range(width):  # small-loop(one row's bytes)
            dst[i * width + b] = given[unsafe_offset=from_row + b]
    return dst^


def _text_rows_of(src: Int, n: Int, rows: List[Int32]) -> List[UInt8]:
    """The listed rows of the `n` texts at `src` (each value and its NUL, one after the other), in that form."""
    var given = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=src)
    var starts = List[Int](capacity=n + 1)
    var at = 0
    # serial by nature: a text starts where the one before it ends
    for _ in range(n):  # native data loop (where each text starts)
        starts.append(at)
        while given[unsafe_offset=at] != 0:  # small-loop(the bytes of one text)
            at += 1
        at += 1
    starts.append(at)
    var dst = List[UInt8](capacity=at)
    for i in range(len(rows)):  # native data loop (the drawn rows)
        for b in range(starts[Int(rows[i])], starts[Int(rows[i]) + 1]):  # small-loop(one text's bytes)
            dst.append(given[unsafe_offset=b])
    return dst^


def _permuted(mut copies: _Copies, first: Int, count: Int, repeats: Int) raises -> MemberMatrix:
    """Blocks first .. first + count - 1: block b is X with column b // repeats shuffled as repeat b % repeats says."""
    var cols = List[Int32](capacity=count)
    var which = List[UInt32](capacity=count)
    for b in range(first, first + count):  # small-loop(the batch's blocks: two words each)
        cols.append(Int32(b // repeats))
        which.append(UInt32(b % repeats))
    return copies.make[True](cols, which, 1, count)


# THE BASELINE of both tables is scored on every row of X, y and sample_weight (scikit-learn's `baseline_score =
# _weights_scorer(scorer, estimator, X, y, sample_weight)` before any draw: audit w550-a7a)


def _own_importances(mut copies: _Copies, entry: MemberStatePtr, seed: UInt64, m: Int, repeats: Int, y: Int,
                     y_dtype: Int, y_cols: Int, weights: Int) raises -> List[Float64]:
    """permutation_importance's table, columns x repeats, by the estimator's own score: one score call a copy, so a
    copy is made, scored and written over by the next."""
    # the member's own score and a score the core composes of a predict (weights, several targets) read X where the
    # predictions do
    copies.open(entry, MEMBER_OP_SCORE, -1)
    var baseline = _own_score(entry, copies.every_row(), y, y_dtype, y_cols, weights)
    var rows = copies.draw(seed, m)
    copies.shuffle(seed, repeats)
    var ys = _text_rows_of(y, copies.n, rows) if (y_dtype & 255) == MEMBER_LABELS_TEXT else _rows_of(
        y, rows, y_cols * member_dtype_bytes(y_dtype))
    var ws = List[Float32]()
    if weights != 0:
        ws = _gather_f32_rows(weights, rows, 1)
    var blocks = copies.d * repeats
    var importances = List[Float64](length=max(blocks, 1), fill=0.0)
    copies.reserve(1)
    for b in range(blocks):  # driver-loop: over the copies (one score call each)
        importances[b] = baseline - _own_score(entry, _permuted(copies, b, 1, repeats), Int(ys.unsafe_ptr()), y_dtype,
                                               y_cols, Int(ws.unsafe_ptr()) if weights != 0 else 0)
    _ = len(ys)  # read by the score calls through their addresses
    _ = len(ws)
    return importances^


def _scorer_importances(mut copies: _Copies, estimator: Int, handle: Int, named: String, seed: UInt64, m: Int,
                        repeats: Int, y: Int, y_dtype: Int, y_cols: Int, weights: Int,
                        mut notices: List[Float64]) raises -> List[Float64]:
    """permutation_importance's table, columns x repeats, by a scorer: one estimator call a batch of copies, then the
    metric of each (its warnings appended to `notices`). Text labels are coded once, here: a row's word is then its
    int32 class code (msel_scorer_call.mojo `msel_scorer_value_of`). `y` negative (lane w1143): the word of a slot of float32
    targets, which the metrics read there; the drawn rows' are gathered into a slot, once."""
    var texts = MselTextLabels()
    if (y_dtype & 255) == MEMBER_LABELS_TEXT:
        texts = msel_scorer_texts(estimator, y, copies.n)
    var whole = msel_scorer_prepare(handle, named, estimator, copies.n, y_cols, weights, texts.copy())
    copies.open(whole.entry, whole.op, whole.query)
    var y32 = List[Float32](length=1 if y < 0 else max(copies.n * y_cols, 1), fill=0.0)
    if y < 0:
        pass
    elif texts.given():
        for i in range(copies.n):  # native data loop (the rows' class codes, as their bits)
            y32[i] = bitcast[DType.float32](texts.codes[i])
    else:
        member_convert(y, y_dtype, y_cols, Int(y32.unsafe_ptr()), MEMBER_F32, copies.n, y_cols, False)
    var baseline = _named_scores(whole, copies.every_row(), 1, y if y < 0 else Int(y32.unsafe_ptr()), notices)[0]
    var rows = copies.draw(seed, m)
    copies.shuffle(seed, repeats)
    var ys32 = List[Float32](length=1 if y < 0 else max(m * y_cols, 1), fill=0.0)
    var ys_there = MemberLeft(MemberHandoff())
    var ys_at = y  # (every row of a y in a slot: its own words)
    if y >= 0:
        var ys = _rows_of(Int(y32.unsafe_ptr()), rows, y_cols * 4)
        unsafe_memcpy(dest=ys32.unsafe_ptr(), src=ys.unsafe_ptr().unsafe_bitcast[Float32](), count=m * y_cols)
        ys_at = Int(ys32.unsafe_ptr())
    elif m != copies.n:
        var numbers = List[Int64](capacity=m)
        for i in range(m):  # native data loop (the drawn rows' numbers, widened)
            numbers.append(Int64(rows[i]))
        ys_there.slot = member_handoff_rows(member_handoff_adopt(copies.route, member_word_view(y, copies.n, y_cols)), numbers)
        ys_at = member_x_word(ys_there.slot.view())
    var ws = List[Float32]()
    if weights != 0:
        ws = _gather_f32_rows(weights, rows, 1)
    var prepared = msel_scorer_prepare(handle, named, estimator, m, y_cols,
                                       Int(ws.unsafe_ptr()) if weights != 0 else 0, texts^)
    var blocks = copies.d * repeats
    var importances = List[Float64](length=max(blocks, 1), fill=0.0)
    var per = _batched(copies.together, blocks, m * copies.d)
    copies.reserve(per)
    var first = 0
    while first < blocks:  # driver-loop: over the batches of copies (one estimator call each)
        var count = min(per, blocks - first)
        var scores = _named_scores(prepared, _permuted(copies, first, count, repeats), count, ys_at, notices)
        for bi in range(count):  # driver-loop: over the batch's copies (one importance each)
            importances[first + bi] = baseline - scores[bi]
        first += count
    _ = len(y32)  # read by the metrics through their addresses
    _ = len(ys32)
    _ = ys_there.slot.given()
    _ = len(ws)
    return importances^


def _batched(together: Bool, blocks: Int, words: Int) -> Int:
    """How many copies of the rows (`words` float32 words each) one estimator call answers: a batch's worth, or ONE for
    a model that reads its rows `together` (MEMBER_ROWS_TOGETHER, core/member_abi.mojo), whose answer for a copy would
    change with the copies stacked beside it: a hidden Markov model reads X as one sequence, a mixed-effects model groups
    its rows by their subject numbers, and so does a search, a pipeline or any other wrapper that holds one."""
    if together:
        return 1
    return max(1, min(blocks, _BATCH_WORDS // max(words, 1)))


struct _Copies(Movable):
    """The rows of X an estimator is asked about and the copies of them with columns replaced, made on its device
    (`device`: it runs on this library's GPU; slots of the hand-off store, X uploaded once) or, on the CPU column, over
    the host's cores. `slots`: its method reads the slots as they are; otherwise each batch of copies is read back once
    into `held_blocks`. `release` frees the slots; the caller runs it on every path."""
    var device: Bool
    var slots: Bool
    var together: Bool   # its method reads the rows of a call together (`_batched`)
    var route: DeviceRoute
    var whole: MemberHandoff
    var rows: MemberHandoff
    var blocks: MemberHandoff
    var table: MemberHandoff
    var held_rows: List[Float32]
    var held_blocks: List[Float32]
    var held_table: List[Int32]
    var held_x: List[Float32]
    var lent: Bool       # `x` is a device address (the call was lent X there)
    var x: Int
    var n: Int
    var m: Int
    var d: Int

    def __init__(out self, route: DeviceRoute, x: Int, n: Int, d: Int, lent: Bool):
        self.device = member_handoff_route(route)
        self.slots = False
        self.together = False
        self.route = route
        self.whole = MemberHandoff()
        self.rows = MemberHandoff()
        self.blocks = MemberHandoff()
        self.table = MemberHandoff()
        self.held_rows = List[Float32]()
        self.held_blocks = List[Float32]()
        self.held_table = List[Int32]()
        self.held_x = List[Float32]()
        self.lent = lent
        self.x = x
        self.n = n
        self.m = n
        self.d = d

    def open(mut self, entry: MemberStatePtr, op: Int, query: Int) raises:
        """X on the device, and what the estimator's method says of it: whether it reads X from a slot
        (core/member_device_io.mojo `member_device_x`; a method served as a query where its kind says so,
        MEMBER_DEVICE_X_QUERY) and whether it reads its rows together. Asked of the state as it stands: a wrapper's
        answer is its fitted models'. One question a call."""
        var mask = member_host_mask(entry[].plan, entry[].state)
        self.together = (mask & MEMBER_ROWS_TOGETHER) != 0
        self.slots = (self.device and member_device_x(mask, op)
                      and (query < 0 or (mask & MEMBER_DEVICE_X_QUERY) != 0))
        if not self.device:
            if self.lent:
                # X lent on the device to an estimator that runs on the CPU: brought home once, as a tensor given to any
                # host step is
                self.held_x = lent_home(self.x, self.n * self.d)
                self.x = Int(self.held_x.unsafe_ptr())
            return
        if not self.lent:
            self.whole = member_handoff_input(self.route, self.x, self.n, self.d)
            return
        # lane w911: the rows lent on the device, copied device to device into the slot (core/member_device_io.mojo
        # MemberLent), which `release` frees as it frees an uploaded one
        var taken = MemberLent(self.route, self.x, self.n, self.d)
        swap(self.whole, taken.slot)
        _ = taken^
        if not self.slots:
            # the estimator's method takes host words: X as given is asked about once (the baseline)
            self.held_x = List[Float32](length=max(self.n * self.d, 1), fill=Float32(0))
            self.x = Int(self.held_x.unsafe_ptr())
            member_handoff_read_view(self.route, self.whole.view(), self.x)

    def release(mut self) raises:
        member_handoff_free(self.blocks)
        member_handoff_free(self.table)
        member_handoff_free(self.rows)
        member_handoff_free(self.whole)

    def every_row(self) -> MemberMatrix:
        """X as given."""
        return self.whole.view() if self.slots else MemberMatrix(self.x, self.n, self.d, MEMBER_F32)

    def draw(mut self, seed: UInt64, m: Int) raises -> List[Int32]:
        """The first m of a shuffle of X's rows (max_samples, without replacement, in draw order) or every row (m the
        rows of X); the copies are then of these rows. Answers their numbers (y and the weights are read at them)."""
        self.m = m
        var drawn = List[Int32](length=m, fill=Int32(0))
        if m == self.n:
            for i in range(m):  # native data loop (every row's number)
                drawn[i] = Int32(i)
            return drawn^
        if self.device:
            var order = member_handoff_shuffles(self.route, self.n, 1, seed, MORE_STREAM_ROWS)
            try:
                var words = member_handoff_part(order, 0, m)  # the row numbers' words
                unsafe_memcpy(dest=drawn.unsafe_ptr(), src=words.unsafe_ptr().unsafe_bitcast[Int32](), count=m)
            finally:
                member_handoff_free(order)
            var wide = List[Int64](length=m, fill=Int64(0))
            for i in range(m):  # native data loop (the drawn numbers, widened)
                wide[i] = Int64(drawn[i])
            self.rows = member_handoff_rows(self.whole, wide)
            return drawn^
        var order = stream_permutation(seed, UInt64(MORE_STREAM_ROWS), self.n)
        for i in range(m):  # native data loop (the drawn rows)
            drawn[i] = order[i]
        self.held_rows = _gather_f32_rows(self.x, drawn, self.d)
        return drawn^

    def shuffle(mut self, seed: UInt64, repeats: Int) raises:
        """The row numbers of every repeat, each repeat shuffling the one before (randstreams/stream.mojo
        `rs_permutation_chain`, one body on either column)."""
        if self.device:
            self.table = member_handoff_shuffles(self.route, self.m, repeats, seed, MORE_STREAM_REPEAT)
            return
        var m = self.m
        var total = m * repeats
        self.held_table = List[Int32](length=total, fill=Int32(0))
        var at = Int(self.held_table.unsafe_ptr())
        var h = rs_permutation_half(UInt64(m))
        var tasks = max(host_predict_task_count_work(total, total * 16 * repeats), 1)
        var chunk = host_predict_chunk(total, tasks)

        def element(t: Int) {imm at, imm m, imm h, imm seed, imm total, imm chunk}:
            var p = _I32P(unsafe_from_address=at)
            for u in range(t * chunk, min((t + 1) * chunk, total)):  # native data loop (one task's elements)
                var r = u // m
                p[unsafe_offset=u] = Int32(Int(rs_permutation_chain(seed, UInt64(MORE_STREAM_REPEAT), UInt64(m), h, r,
                                                      UInt64(u - r * m))))

        host_parallelize(element, tasks)

    def reserve(mut self, count: Int) raises:
        """Room for `count` copies, written again by every batch."""
        if self.device:
            self.blocks = member_handoff_new(self.route, count * self.m, self.d)
        if not self.slots:
            self.held_blocks = List[Float32](length=max(count * self.m * self.d, 1), fill=Float32(0))

    def make[TAKES_ROWS: Bool](mut self, cols: List[Int32], words: List[UInt32], k: Int, count: Int) raises -> MemberMatrix:
        """`count` copies with `k` columns each replaced (core/replaced_blocks.mojo): by the values in `words`, or with
        TAKES_ROWS by the rows of the repeats `words` names. Their stacked rows."""
        if self.device:
            if self.rows.given():
                member_handoff_replaced(self.rows, self.blocks, cols, words, k, count,
                                        self.table.slot if TAKES_ROWS else -1)
            else:
                member_handoff_replaced(self.whole, self.blocks, cols, words, k, count,
                                        self.table.slot if TAKES_ROWS else -1)
            var stacked = self.blocks.view()
            stacked.rows = count * self.m
            if self.slots:
                return stacked
            var back = MemberMatrix(Int(self.held_blocks.unsafe_ptr()), stacked.rows, self.d, MEMBER_F32)
            member_handoff_read_view(self.route, stacked, back.data)
            return back
        var src = Int(self.held_rows.unsafe_ptr()) if len(self.held_rows) > 0 else self.x
        replaced_blocks_host[TAKES_ROWS](Int(self.held_blocks.unsafe_ptr()), src, Int(self.held_table.unsafe_ptr()),
                                         Int(cols.unsafe_ptr()), Int(words.unsafe_ptr()), self.m, self.d, k, count)
        _ = len(self.held_table)  # read through their addresses above
        _ = len(cols)
        _ = len(words)
        return MemberMatrix(Int(self.held_blocks.unsafe_ptr()), count * self.m, self.d, MEMBER_F32)


def _own_score(entry: MemberStatePtr, x: MemberMatrix, ys_at: Int, y_dtype: Int, y_cols: Int, w_at: Int) raises -> Float64:
    """The estimator's own score (scoring=None and a score that is no accuracy or R^2) of the rows `x`: the C library's
    score call (y, x.rows rows of `y_dtype` at `ys_at`, as given, its labels coded by the call)."""
    var ask = MemberCall(entry[].plan.route, entry[].state)
    ask.x = x
    ask.y = MemberMatrix(ys_at, x.rows, y_cols, y_dtype)
    if w_at != 0:
        ask.weights = MemberMatrix(w_at, x.rows, 1, MEMBER_F32)
    ask.flags = 0
    member_host_apply(entry[].plan, entry[].record, MEMBER_OP_SCORE, ask)
    return ask.value


def _named_scores(prepared: MselScorerPrepared, x: MemberMatrix, count: Int, ys_at: Int,
                  mut notices: List[Float64]) raises -> List[Float64]:
    """The scorer's value of each of the `count` blocks stacked in `x`: ONE estimator call over the stacked blocks, then
    the metric per block against y (a block's rows of float32 words at `ys_at`), its warnings appended to `notices`."""
    var out = List[Float64](capacity=count)
    var m = x.rows // count
    var kept = List[ResultArray]()
    msel_scorer_answer(prepared, x, kept)
    ref answer = kept[0]
    if answer.rows != count * m:
        raise Error("ValueError: Found input variables with inconsistent numbers of samples: [" + String(count * m)
                    + ", " + String(answer.rows) + "]")
    var codes = msel_scorer_predicted(prepared, answer)  # (labels predicted as texts: their class codes, all blocks at once)
    var coded = len(codes) > 0
    var dtype = MEMBER_I32 if coded else answer.dtype
    var cols = 1 if coded else max(answer.cols, 1)
    var item = member_dtype_bytes(dtype)
    var src = Int(codes.unsafe_ptr()) if coded else Int(answer.data.unsafe_ptr())
    for b in range(count):  # driver-loop: over the blocks (the metric of each)
        out.append(msel_scorer_value_of(prepared, src + b * m * cols * item, dtype, m, cols, ys_at, notices))
    _ = len(codes)
    _ = len(kept)  # the answer's bytes were read through their address
    return out^


# ---------------------------------------------------------------- 7 partial_dependence


def _axis_between(lo: Float64, hi: Float64, resolution: Int) raises -> List[Float64]:
    """numpy's linspace between a feature's two mquantiles, refused when they are close."""
    if isclose(lo, hi):
        raise Error("ValueError: percentiles are too close to each other, unable to build the grid. Please choose "
                    + "percentiles that are further apart.")
    return linspace(lo, hi, resolution)


def _axis_device(copies: _Copies, col: Int, categorical: Bool, p0: Float64, p1: Float64,
                 resolution: Int) raises -> List[Float64]:
    """`_axis` of a column of X on the device: sorted and its distinct values listed there; the axis' own values, or
    the four order statistics its quantiles read, come back."""
    var distinct = 0
    var numbers = 0
    var column = member_handoff_sorted(copies.whole, col, distinct, numbers)
    try:
        if categorical or distinct < resolution or numbers == 0:
            var words = member_handoff_part(column, copies.n, distinct)
            var uniques = List[Float64](capacity=distinct)
            for i in range(distinct):  # small-loop(the axis' values)
                uniques.append(Float64(words[i]))
            return uniques^
        if numbers == 1:
            var one = Float64(member_handoff_part(column, 0, 1)[0])
            return _axis_between(one, one, resolution)
        var g0 = Float64(0.0)
        var g1 = Float64(0.0)
        var k0 = mquantile_place(numbers, p0, g0)
        var k1 = mquantile_place(numbers, p1, g1)
        var v = member_handoff_part(column, k0 - 1, 2, k1 - 1)
        return _axis_between(mquantile_between(Float64(v[0]), Float64(v[1]), g0),
                             mquantile_between(Float64(v[2]), Float64(v[3]), g1), resolution)
    finally:
        member_handoff_free(column)


def _axis(x: Int, n: Int, d: Int, col: Int, categorical: Bool, p0: Float64, p1: Float64,
          resolution: Int) raises -> List[Float64]:
    """`_grid_from_X`'s axis of one feature: its sorted unique values when it is categorical or has fewer than
    grid_resolution of them, else numpy's linspace between its two mquantiles."""
    var values = List[Float64](capacity=max(n, 1))
    var src = _F32P(unsafe_from_address=x)
    for r in range(n):  # native data loop (one column; both zeros the positive one, as the device's keys)
        var v = Float64(src[unsafe_offset=r * d + col])
        values.append(v if v != 0.0 else 0.0)

    def ascending(a: Float64, b: Float64) {imm n} -> Bool:
        _ = n
        if isnan(a):
            return False
        return isnan(b) or a < b

    sort(Span(unsafe_ptr=values.unsafe_ptr(), length=n), ascending)
    var uniques = List[Float64]()
    for r in range(n):  # native data loop (numpy's unique: equal neighbours once, one NaN)
        if r == 0 or not (values[r] == values[r - 1] or (isnan(values[r]) and isnan(values[r - 1]))):
            uniques.append(values[r])
    if categorical or len(uniques) < resolution:
        return uniques^
    var finite = List[Float64]()
    for r in range(n):  # native data loop (mquantiles leaves NaN out)
        if not isnan(values[r]):
            finite.append(values[r])
    if len(finite) == 0:
        return uniques^
    var lo = mquantile(finite, p0)
    var hi = mquantile(finite, p1)
    return _axis_between(lo, hi, resolution)


def _fitted_or_refuse(entry: MemberStatePtr) raises:
    """scikit-learn's check_is_fitted before anything is computed. The record's word says a FIT ran; lane w876: a state
    whose class has no such fit (the conformal wrappers fit by a named method, which the record does not see) is its
    member's to refuse at the first prediction, and a Sequential is fitted once it holds parameters, by a fit or by
    load_state_dict: its export of them is asked, which refuses an unfitted one in these words. Both were refused here
    however they were fitted. One Bool read for every fitted state, once per call."""
    if entry[].record.fitted or len(entry[].record.fit_inputs) == 0:
        return
    if entry[].plan.family == MEMBER_FAMILY_NN_SEQUENTIAL:
        var ask = MemberCall(entry[].plan.route, entry[].state)
        ask.block = MEMBER_BLOCK_SCALARS
        _ = member_call(entry[].plan.member, MEMBER_OP_EXPORT, ask)
        return
    raise Error("NotFittedError: This " + entry[].record.name + " instance is not fitted yet. Call 'fit' with "
                + "appropriate arguments before using this estimator.")


def inspection_partial_dependence(a: _IntP, q: _IntP, f: _F64P) raises -> Int:
    """`partial_dependence(estimator, X, features, *, ...)` (module note): the grid (the cartesian product of each
    feature's axis, the last feature fastest), then the trees' own traversal ('recursion') or for each grid point X
    with the features' columns set to it, the estimator's response (predict for a regressor; predict_proba, else
    decision_function, for a classifier: the second class's column for two classes), averaged over the rows (weighted
    by sample_weight) and kept per row for kind='individual'. Returns the RESULT handle."""
    var x = a[unsafe_offset=0]
    var n = q[unsafe_offset=0]
    var d = q[unsafe_offset=1]
    var weights = a[unsafe_offset=2]
    var estimator = q[unsafe_offset=5]
    if estimator == 0:
        raise Error("TypeError: partial_dependence(): estimator is a Mojolearn estimator (a state handle of this "
                    + "library)")
    var entry = member_state_find(estimator)
    _fitted_or_refuse(entry)
    var role = entry[].record.role
    if role != SCHEMA_ESTIMATOR_CLASSIFIER and role != SCHEMA_ESTIMATOR_REGRESSOR:
        raise Error("ValueError: 'estimator' must be a fitted regressor or classifier.")
    var response = q[unsafe_offset=11]
    var method = q[unsafe_offset=12]
    var kind = q[unsafe_offset=13]
    var resolution = q[unsafe_offset=18]
    if role == SCHEMA_ESTIMATOR_REGRESSOR and response != 0:
        raise Error("ValueError: The response_method parameter is ignored for regressors and must be 'auto'.")
    if kind != 0 and method == 2:
        raise Error("ValueError: The 'recursion' method only applies when 'kind' is set to 'average'")
    if method == 2 and weights != 0:
        raise Error("ValueError: The 'recursion' method can only be applied when sample_weight is None.")
    # (audit w707a) 'auto' is scikit-learn's choice: 'recursion' for the classes that have it (GradientBoosting* with
    # init=None only) where the average alone is asked and the rows carry no weights, else 'brute'
    var recursion = method == 2
    if method == 0 and kind == 0 and weights == 0 and recursion_serves(entry[].record.name):
        recursion = True
        for i in range(len(entry[].record.keys)):  # small-loop(the model's named values)
            if entry[].record.keys[i] == "init" and entry[].record.values[i].kind != SCHEMA_VALUE_NONE:
                recursion = False
    if recursion:
        if not recursion_serves(entry[].record.name):
            raise Error(RECURSION_TYPES)
        if response == 1:
            raise Error("ValueError: With the 'recursion' method, the response_method must be 'decision_function'. "
                        + "Got predict_proba.")
    # the percentiles and the grid resolution (`_grid_from_X`'s checks, in its order)
    var pcount = q[unsafe_offset=15]
    var pct = _F64P(unsafe_from_address=a[unsafe_offset=4])
    if a[unsafe_offset=4] == 0 or pcount != 2:
        raise Error("ValueError: 'percentiles' must be a sequence of 2 elements.")
    var p0 = pct[unsafe_offset=0]
    var p1 = pct[unsafe_offset=1]
    if not (p0 >= 0.0 and p0 <= 1.0 and p1 >= 0.0 and p1 <= 1.0):
        raise Error("ValueError: 'percentiles' values must be in [0, 1].")
    if p0 >= p1:
        raise Error("ValueError: percentiles[0] must be strictly less than percentiles[1].")
    if resolution <= 1:
        raise Error("ValueError: 'grid_resolution' must be strictly greater than 1.")
    # the features (column numbers or names), which of them are categorical, and the grids given for them
    var asked = inspection_features(
        fn_text(a[unsafe_offset=5], q[unsafe_offset=16]), fn_text(a[unsafe_offset=6], q[unsafe_offset=17]),
        fn_text(a[unsafe_offset=3], q[unsafe_offset=9]),
        inspection_feature_names(fn_text(a[unsafe_offset=7], q[unsafe_offset=7]), q[unsafe_offset=8]), d)
    # the response method
    ref e = schema_estimator_ref(entry[].record.index)[]
    var op = MEMBER_OP_PREDICT
    var method_index = schema_method_find(e, String("predict"))
    if role == SCHEMA_ESTIMATOR_CLASSIFIER:
        var proba = schema_method_find(e, String("predict_proba"))
        var decision = schema_method_find(e, String("decision_function"))
        if response == 1 or (response == 0 and proba >= 0):
            if proba < 0:
                raise Error("AttributeError: " + e.name + " has none of the following attributes: predict_proba.")
            op = MEMBER_OP_PREDICT_PROBA
            method_index = proba
        elif decision >= 0:
            op = MEMBER_OP_DECISION
            method_index = decision
        else:
            raise Error("AttributeError: " + e.name + " has none of the following attributes: "
                        + ("decision_function." if response == 2 else "predict_proba, decision_function."))
    if method_index < 0:
        raise Error("AttributeError: " + e.name + " has none of the following attributes: predict.")
    var query = e.methods[method_index].query
    # GradientBoosting's response is its raw score, asked by name (its predict answers a classification loss's class)
    var asked_keys = List[String]()
    var asked_values = List[SchemaValue]()
    if e.name == "GradientBoosting" and op == MEMBER_OP_PREDICT:
        asked_keys.append(String("prediction_type"))
        asked_values.append(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, String("RawFormulaVal")))
    var copies = _Copies(entry[].plan.route, x, n, d, on_device(q[unsafe_offset=INSPECTION_X_DTYPE]))
    try:
        copies.open(entry, op, query)
        return _dependence(copies, entry, asked, p0, p1, resolution, kind, op, query, recursion, weights, asked_keys,
                           asked_values)
    finally:
        copies.release()


def _init_shown(entry: MemberStatePtr) -> String:
    """The str of the model's `init` when it was given one, "" for None. A scan of the few named values, once per call."""
    for i in range(len(entry[].record.keys)):  # small-loop(the model's named values)
        if entry[].record.keys[i] == "init" and entry[].record.values[i].kind != SCHEMA_VALUE_NONE:
            return schema_text_str(entry[].record.values[i])
    return String("")


def _dependence(mut copies: _Copies, entry: MemberStatePtr, asked: InspectionFeatures, p0: Float64, p1: Float64,
                resolution: Int, kind: Int, op: Int, query: Int, recursion: Bool, weights: Int,
                asked_keys: List[String], asked_values: List[SchemaValue]) raises -> Int:
    """partial_dependence past its checks: the grid, the averages, the RESULT. `asked_keys` / `asked_values`: the named
    values of the response's call (GradientBoosting's prediction_type; none for every other class)."""
    var n = copies.n
    var d = copies.d
    ref features = asked.columns
    ref categorical = asked.categorical
    var nf = len(features)
    # the grid
    var axes = List[List[Float64]]()
    var extents = List[Int]()
    var points = 1
    for j in range(nf):  # driver-loop: over the features (one axis each)
        if asked.has_custom[j]:
            axes.append(asked.custom[j].copy())  # the caller's own grid, as given
        elif copies.device:
            axes.append(_axis_device(copies, features[j], categorical[j], p0, p1, resolution))
        else:
            axes.append(_axis(copies.x, n, d, features[j], categorical[j], p0, p1, resolution))
        extents.append(len(axes[j]))
        points *= len(axes[j])
    var grid = List[Float64](capacity=max(points * nf, 1))
    var coords = List[Int](length=nf, fill=0)  # (audit w550-a7a: one list for every grid point, not one each)
    for g in range(points):  # native data loop (the cartesian product, the last feature fastest)
        var rest = g
        for jj in range(nf):  # small-loop(the features, last first)
            var j = nf - 1 - jj
            coords[j] = rest % extents[j]
            rest = rest // extents[j]
        for j in range(nf):  # small-loop(the features)
            grid.append(axes[j][coords[j]])
    var outputs = 0
    var average = List[Float64]()
    if recursion:
        # the trees' weighted traversal (model_selection/inspection_recursion.mojo): no row of X is predicted
        var trees = recursion_trees(entry[].plan, entry[].state, entry[].record.name)
        recursion_prepare(trees, features, entry[].plan.family == MEMBER_FAMILY_GBDT)
        average = recursion_average(trees, features, grid, points, copies.device, copies.route)
        outputs = trees.outputs
        return _answer(axes, extents, outputs, n, kind, average, List[Float64](), True, _init_shown(entry))
    # the predictions, batched over grid points
    var per = _batched(copies.together, points, n * d)
    var individual = List[Float64]()
    var keep_rows = kind != 0
    copies.reserve(per)
    var first = 0
    while first < points:  # driver-loop: over the batches of grid points (one estimator call each)
        var count = min(per, points - first)
        var cols_set = List[Int32](capacity=count * nf)
        var values = List[UInt32](capacity=count * nf)
        for at in range(first * nf, (first + count) * nf):  # small-loop(the batch's grid points: their coordinates)
            cols_set.append(Int32(features[at % nf]))
            values.append(bitcast[DType.uint32](Float32(grid[at])))
        var call = MemberCall(entry[].plan.route, entry[].state)
        call.x = copies.make[False](cols_set, values, nf, count)
        call.flags = 0
        if query >= 0:
            call.flags = MEMBER_FAMILY_QUERY
            call.block = query
        var kept = List[ResultArray]()
        # (lane w1442) an answer that is averaged and not given stays on the device where its member leaves it there; before, it came
        # home, was widened and went up again. One that does not is counted: it crosses for the averages
        member_host_call_result(entry[].plan, entry[].record, op, call, asked_keys, asked_values, kept,
                                answers_there=copies.slots and not keep_rows)
        if len(kept) == 0 or kept[0].rows != count * n:
            for k in range(len(kept)):  # small-loop(the call's fields)
                result_field_free(kept[k])
            raise Error("RuntimeError: mojolearn core: " + entry[].record.name
                        + " answered no response for partial_dependence")
        var cols = max(kept[0].cols, 1)
        var stays = kept[0].on_device()
        var wide = List[Float64](length=1 if stays else max(count * n * cols, 1), fill=0.0)
        if not stays:
            member_convert(Int(kept[0].data.unsafe_ptr()), kept[0].dtype, cols, Int(wide.unsafe_ptr()), MEMBER_F64,
                           count * n, cols, False)
            if copies.device and not keep_rows:
                lent_home_counted()
        var binary = op == MEMBER_OP_PREDICT_PROBA and cols == 2  # (a classifier's only method of that name)
        var take = 1 if binary else 0
        var outs = 1 if binary else cols
        if outputs == 0:
            outputs = outs
            average = List[Float64](length=outputs * points, fill=0.0)
            if keep_rows:
                individual = List[Float64](length=outputs * n * points, fill=0.0)
        var wide_at = Int(wide.unsafe_ptr())
        # numpy's average over each grid point's rows (core/row_averages.mojo, one body on either column)
        var means = List[Float64](length=count * outputs + 1, fill=0.0)
        if stays:
            try:
                # (float32 or float64: the two a member leaves for a caller that keeps answers there, core/member_host_door.mojo)
                member_device_averages(copies.route, kept[0].device_word(0), weights, n, cols, take, outputs, count,
                                       Int(means.unsafe_ptr()),
                                       AVERAGES_F64_THERE if kept[0].device_word(5) == 8 else AVERAGES_F32_THERE)
            finally:
                result_field_free(kept[0])
        elif copies.device:
            member_device_averages(copies.route, wide_at, weights, n, cols, take, outputs, count,
                                   Int(means.unsafe_ptr()))
        else:
            row_averages_host(wide_at, weights, n, cols, take, outputs, count, Int(means.unsafe_ptr()))
        if means[count * outputs] == 0.0:
            raise Error("ZeroDivisionError: Weights sum to zero, can't be normalized")
        for g in range(count):  # driver-loop: over the batch's grid points (one average an output)
            for o in range(outputs):  # small-loop(the outputs)
                average[o * points + first + g] = means[g * outputs + o]
        if keep_rows:
            var ind_at = Int(individual.unsafe_ptr())
            var nout = outputs

            def lay(row: Int) {imm wide_at, imm ind_at, imm n, imm cols, imm take, imm nout, imm points, imm first,
                               imm count}:
                # the RESULT's axis order: the outputs, the rows, the grid (the response's words, moved)
                var src = _F64P(unsafe_from_address=wide_at)
                var ind = _F64P(unsafe_from_address=ind_at)
                for o in range(nout):  # small-loop(the outputs)
                    for gi in range(count):  # native data loop (one row's grid points)
                        ind[unsafe_offset=(o * n + row) * points + first + gi] = src[unsafe_offset=(gi * n + row) * cols + take + o]

            host_parallelize(lay, n, 4 * n * nout * count)  # a row: a word moved an output and grid point, strided
        _ = len(wide)
        _ = len(kept)
        _ = len(individual)
        first += count
    return _answer(axes, extents, outputs, n, kind, average, individual, False, String(""))


def _answer(axes: List[List[Float64]], extents: List[Int], outputs: Int, n: Int, kind: Int, average: List[Float64],
            individual: List[Float64], recursion: Bool, start: String) raises -> Int:
    """partial_dependence's RESULT (module note): the grid's axes, then the average and / or the rows' responses.
    `recursion`: the trees were traversed and no row was predicted; `start` then says the boosting's `init`, "" for
    None (`_init_shown`)."""
    var nf = len(axes)
    var fields = List[ResultArray]()
    var nesting = ResultNesting()
    for j in range(nf):  # small-loop(the features: one grid axis each)
        fields.append(_vector(String("grid_values.") + String(j), axes[j]))
    nesting.as_list(String("grid_values"), nf)
    if kind == 0 or kind == 2:
        var shape: List[Int] = [outputs]
        for j in range(nf):  # small-loop(the grid's extents)
            shape.append(extents[j])
        fields.append(_shaped(String("average"), average, shape))
    if kind != 0:
        var shape: List[Int] = [outputs, n]
        for j in range(nf):  # small-loop(the grid's extents)
            shape.append(extents[j])
        fields.append(_shaped(String("individual"), individual, shape))
    fields.extend(nesting.fields())
    if start.byte_length() > 0:
        # scikit-learn's warning (sklearn/ensemble/_gb.py `_compute_partial_dependence_recursion`): the trees alone are
        # traversed, without the part `init` has in the prediction
        var texts: List[String] = ["Using recursion method with a non-constant init predictor will lead to incorrect "
            + "partial dependence values. Got init=" + start + "."]
        var kinds: List[Int] = [MEMBER_NOTICE_CATEGORY_USER]
        result_notices_append(fields, texts, kinds)
    if recursion:
        _host_ran(fields, String("inspection.partial_dependence"), String("the mean leaf value under each node"),
                  String("a node's value follows its children's; the walk of the trees at the grid's points runs on the "
                         + "device"))
    return result_mint(-1, fields^)
