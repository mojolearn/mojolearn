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

partial_dependence REQUEST: addresses 0 X, 2 sample_weight, 4 percentiles (two float64 words, count int 15),
5 features (int64 words, count int 16, flag int 24: given as integers), 6 categorical_features (count int 17, flag int
2: integers; a mask of d bools or column numbers); ints 0 n, 1 d, 5 the estimator, 11 response_method (0 'auto', 1
'predict_proba', 2 'decision_function'), 12 method (0 'auto', 1 'brute', 2 'recursion'), 13 kind (0 'average', 1
'individual', 2 'both'), 18 grid_resolution. RESULT: grid_values (a list: one float64 array per feature),
average (n_outputs x the grid's extents) and / or individual (n_outputs x n_samples x the grid's extents).

THE DRAWS (random_state, `seed_of_none`'s fixed sampler group for None: the same draws at every call): the rows of
max_samples and each repeat's permutation are RandomStream's permutations (ensemble/meta_more_run.mojo
`stream_permutation`, the one permutation body): Mojolearn's own stream, the same values on the CPU and every GPU for
one seed; it does not reproduce NumPy's numbers, so the importances differ from scikit-learn's for the same seed.
method='recursion' (audit w707a), and 'auto' where scikit-learn picks it: the trees' weighted traversal
(model_selection/inspection_recursion.mojo), which reads the fitted trees and predicts no row.

WHERE: every prediction and score is the estimator's and the metric's own, on their device. The copies of X with a column
changed, the averages over the rows and method='recursion''s traversal are made over the host's cores on every library, and
a GPU library says so in a notice (core/host_ran.mojo).

CARE: once per call; nothing kept. SECOND BINARY: the C library only (it reads the C state table).
"""
from std.math import isnan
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
from core.result_store import ResultArray, ResultNesting, result_mint
from core.member_abi import (
    MemberCall, MemberMatrix, MEMBER_F32, MEMBER_F64, MEMBER_I64, MEMBER_OP_PREDICT, MEMBER_OP_PREDICT_PROBA,
    MEMBER_OP_DECISION, MEMBER_OP_SCORE, MEMBER_FAMILY_QUERY, member_dtype_bytes,
)
from core.member_convert import member_convert
from core.member_labels_types import MEMBER_LABELS_TEXT
from core.member_state_entry import member_state_find
from core.member_schema_cache import schema_estimator_ref
from core.member_schema_run import schema_method_find
from core.member_schema_types import (
    SchemaValue, SCHEMA_ESTIMATOR_CLASSIFIER, SCHEMA_ESTIMATOR_REGRESSOR, SCHEMA_SCORE_ACCURACY, SCHEMA_SCORE_R2,
    SCHEMA_SCORE_R2_WEIGHTED, SCHEMA_VALUE_NONE,
)
from core.member_families import MEMBER_FAMILY_GBDT
from model_selection.inspection_recursion import (
    RECURSION_TYPES, recursion_average, recursion_prepare, recursion_serves, recursion_trees,
)
from core.member_host_door import member_host_call_result, member_host_apply
from model_selection.msel_scorer_call import (
    MselScorerPrepared, msel_scorer_prepare, msel_scorer_answer, msel_scorer_value_of,
)
from ensemble.meta_more_run import linspace, isclose, mquantile
# audit w550-a7a: the draws are RandomStream's one permutation body (was a second sort-by-uniform permutation here)
from ensemble.meta_more_run import stream_permutation, MORE_STREAM_ROWS, MORE_STREAM_REPEAT

comptime _IntP = MutPointer[Int, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]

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
        var r = Int(_I32P(unsafe_from_address=rows_at)[i])
        var a = _F32P(unsafe_from_address=src)
        var b = _F32P(unsafe_from_address=dst_at)
        for c in range(width):  # native data loop (one row's words)
            b[i * width + c] = a[r * width + c]

    if m > 0:
        host_parallelize(task, m)
    return dst^


def _vector(name: String, values: List[Float64]) -> ResultArray:
    var data = field_bytes(len(values), MEMBER_F64)
    var dst = _F64P(unsafe_from_address=Int(data.unsafe_ptr()))
    for i in range(len(values)):  # driver-loop: over one field's values (once per call)
        dst[i] = values[i]
    return field_vector(name, MEMBER_F64, len(values), data^)


def _shaped(name: String, values: List[Float64], shape: List[Int]) -> ResultArray:
    """A float64 field of `shape` (rank 1 .. 8; row-major `values`)."""
    var data = field_bytes(len(values), MEMBER_F64)
    var dst = _F64P(unsafe_from_address=Int(data.unsafe_ptr()))
    for i in range(len(values)):  # driver-loop: over one field's values (once per call)
        dst[i] = values[i]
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
    var x = a[0]
    var n = q[0]
    var d = q[1]
    var y = a[1]
    if y == 0:
        raise Error("TypeError: permutation_importance() missing 1 required positional argument: 'y'")
    var y_dtype = q[3]
    var y_cols = max(q[25], 1)
    if (y_dtype & 255) == MEMBER_LABELS_TEXT:
        raise Error("NotImplementedError: mojolearn: permutation_importance scores numeric targets; give y's labels as "
                    + "numbers (encode text labels first, e.g. with LabelEncoder)")
    var weights = a[2]
    var estimator = q[5]
    if estimator == 0:
        raise Error("TypeError: permutation_importance(): estimator is a Mojolearn estimator (a state handle of this "
                    + "library)")
    var repeats = q[18]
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
        var frac = f[0]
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
    var handle = q[7]
    if handle == 0 and q[8] > 0:
        named = fn_text(a[3], q[8])
    elif handle == 0:
        if entry[].record.score == SCHEMA_SCORE_ACCURACY:
            named = String("accuracy")
        elif entry[].record.score == SCHEMA_SCORE_R2 or entry[].record.score == SCHEMA_SCORE_R2_WEIGHTED:
            named = String("r2")
    var own = handle == 0 and named.byte_length() == 0
    # THE ROWS: max_samples' draw (without replacement, in draw order) or every row
    var rows = List[Int32]()
    if m < n:
        var order = stream_permutation(seed, UInt64(MORE_STREAM_ROWS), n)
        for i in range(m):  # native data loop (the drawn rows)
            rows.append(order[i])
    else:
        for i in range(n):  # native data loop (every row)
            rows.append(Int32(i))
    var xs = _gather_f32_rows(x, rows, d)
    var y_item = member_dtype_bytes(y_dtype)
    var ys_bytes = List[UInt8](length=max(m * y_cols * y_item, 1), fill=UInt8(0))
    for i in range(m):  # native data loop (y at the drawn rows, its own dtype)
        for b in range(y_cols * y_item):  # small-loop(one row's bytes)
            ys_bytes[i * y_cols * y_item + b] = MutPointer[UInt8, MutUntrackedOrigin](
                unsafe_from_address=y)[Int(rows[i]) * y_cols * y_item + b]
    var ws = List[Float32]()
    if weights != 0:
        ws = _gather_f32_rows(weights, rows, 1)
    var ys32 = List[Float32]()
    if not own:
        ys32 = List[Float32](length=max(m * y_cols, 1), fill=0.0)
        member_convert(Int(ys_bytes.unsafe_ptr()), y_dtype, y_cols, Int(ys32.unsafe_ptr()), MEMBER_F32, m, y_cols, False)
    var w_at = Int(ws.unsafe_ptr()) if weights != 0 else 0
    # each repeat's row positions: the previous repeat's permuted by a fresh permutation (stream 1 + r)
    var positions = List[List[Int32]](capacity=repeats)
    var current = List[Int32](capacity=m)
    for i in range(m):  # native data loop (the identity)
        current.append(Int32(i))
    for r in range(repeats):  # driver-loop: over the repeats (one permutation each)
        var shuffle = stream_permutation(seed, UInt64(MORE_STREAM_REPEAT + r), m)
        var nxt = List[Int32](capacity=m)
        for i in range(m):  # native data loop (the permutation applied)
            nxt.append(current[Int(shuffle[i])])
        positions.append(nxt.copy())
        current = nxt^
    # the blocks: block b = (column b // repeats, repeat b % repeats), batched
    var blocks = d * repeats
    var importances = List[Float64](length=max(blocks, 1), fill=0.0)
    var pos_at = List[Int](capacity=repeats)
    for r in range(repeats):  # driver-loop: over the repeats (their positions' addresses)
        pos_at.append(Int(positions[r].unsafe_ptr()))
    var pos_list = Int(pos_at.unsafe_ptr())
    var xs_at = Int(xs.unsafe_ptr())
    # THE BASELINE is scored on every row of X, y and sample_weight (scikit-learn's `baseline_score = _weights_scorer(
    # scorer, estimator, X, y, sample_weight)` before any draw: audit w550-a7a, it was scored on max_samples' rows)
    if own:
        var baseline = _own_scores(estimator, x, 1, n, d, y, y_dtype, y_cols, weights)[0]
        var first = 0
        var per = max(1, min(blocks, _BATCH_WORDS // max(m * d, 1)))
        while first < blocks:  # driver-loop: over the batches of blocks (their builds; one score call per block)
            var count = min(per, blocks - first)
            var stacked = List[Float32](length=max(count * m * d, 1), fill=0.0)
            _build_blocks(Int(stacked.unsafe_ptr()), xs_at, pos_list, first, count, m, d, repeats)
            var scores = _own_scores(estimator, Int(stacked.unsafe_ptr()), count, m, d, Int(ys_bytes.unsafe_ptr()),
                                     y_dtype, y_cols, w_at)
            for bi in range(count):  # driver-loop: over the batch's blocks (one importance each)
                importances[first + bi] = baseline - scores[bi]
            _ = len(stacked)
            first += count
    else:
        var prepared = msel_scorer_prepare(handle, named, estimator, m, y_cols, w_at)
        var ys_at = Int(ys32.unsafe_ptr())
        var baseline = Float64(0.0)
        if m == n:
            baseline = _named_scores(prepared, estimator, xs_at, 1, m, d, ys_at)[0]
        else:
            var whole = msel_scorer_prepare(handle, named, estimator, n, y_cols, weights)
            var y32 = List[Float32](length=max(n * y_cols, 1), fill=0.0)
            member_convert(y, y_dtype, y_cols, Int(y32.unsafe_ptr()), MEMBER_F32, n, y_cols, False)
            baseline = _named_scores(whole, estimator, x, 1, n, d, Int(y32.unsafe_ptr()))[0]
            _ = len(y32)  # read by the metric through its address
        var first = 0
        var per = max(1, min(blocks, _BATCH_WORDS // max(m * d, 1)))
        while first < blocks:  # driver-loop: over the batches of blocks (one estimator call each)
            var count = min(per, blocks - first)
            var stacked = List[Float32](length=max(count * m * d, 1), fill=0.0)
            _build_blocks(Int(stacked.unsafe_ptr()), xs_at, pos_list, first, count, m, d, repeats)
            var scores = _named_scores(prepared, estimator, Int(stacked.unsafe_ptr()), count, m, d, ys_at)
            for bi in range(count):  # driver-loop: over the batch's blocks (one importance each)
                importances[first + bi] = baseline - scores[bi]
            _ = len(stacked)
            first += count
    _ = len(positions)
    _ = len(pos_at)
    _ = len(xs)
    _ = len(ys_bytes)
    _ = len(ys32)
    _ = len(ws)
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
        bd[i] = importances[i]
    fields.append(field_matrix(String("importances"), MEMBER_F64, d, repeats, block_data^))
    _host_ran(fields, String("inspection.permutation_importance"), String("making the permuted copies of X"),
              String("the estimator reads its rows from host memory; the predictions run on its own device"))
    return result_mint(-1, fields^)


def _build_blocks(stacked: Int, xs_at: Int, pos_list: Int, b0: Int, count: Int, m: Int, d: Int, repeats: Int):
    """Blocks b0 .. b0 + count - 1 of permutation_importance stacked at `stacked` (each m x d float32): the drawn rows
    with column b // repeats taken at repeat b % repeats' positions. One block per host task."""

    def build(bi: Int) {imm stacked, imm xs_at, imm pos_list, imm b0, imm m, imm d, imm repeats}:
        var b = b0 + bi
        var col = b // repeats
        var r = b % repeats
        var src = _F32P(unsafe_from_address=xs_at)
        var dst = _F32P(unsafe_from_address=stacked + bi * m * d * 4)
        var pos = _I32P(unsafe_from_address=MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=pos_list)[r])
        for i in range(m):  # native data loop (one block's rows)
            for c in range(d):  # native data loop (one row's columns)
                dst[i * d + c] = src[i * d + c]
            dst[i * d + col] = src[Int(pos[i]) * d + col]

    if count > 0:
        host_parallelize(build, count)


def _own_scores(estimator: Int, x: Int, count: Int, m: Int, d: Int, ys_at: Int, y_dtype: Int, y_cols: Int,
                w_at: Int) raises -> List[Float64]:
    """The estimator's own score (scoring=None and a score that is no accuracy or R^2) of each of `count` blocks of m
    rows stacked at `x`: the C library's score call per block (y, m rows of `y_dtype` at `ys_at`, as given, its labels
    coded by the call)."""
    var out = List[Float64](capacity=count)
    var entry = member_state_find(estimator)
    for b in range(count):  # driver-loop: over the blocks (the estimator's own score, one call each)
        var ask = MemberCall(entry[].plan.route, entry[].state)
        ask.x = MemberMatrix(x + b * m * d * 4, m, d, MEMBER_F32)
        ask.y = MemberMatrix(ys_at, m, y_cols, y_dtype)
        if w_at != 0:
            ask.weights = MemberMatrix(w_at, m, 1, MEMBER_F32)
        ask.flags = 0
        member_host_apply(entry[].plan, entry[].record, MEMBER_OP_SCORE, ask)
        out.append(ask.value)
    return out^


def _named_scores(prepared: MselScorerPrepared, estimator: Int, x: Int, count: Int, m: Int, d: Int,
                  ys_at: Int) raises -> List[Float64]:
    """The scorer's value of each of `count` blocks of m rows stacked at `x`: ONE estimator call over the stacked
    blocks, then the metric per block against y (m float32 words at `ys_at`)."""
    var out = List[Float64](capacity=count)
    var kept = List[ResultArray]()
    msel_scorer_answer(prepared, x, count * m, d, kept)
    ref answer = kept[0]
    if answer.rows != count * m:
        raise Error("ValueError: Found input variables with inconsistent numbers of samples: [" + String(count * m)
                    + ", " + String(answer.rows) + "]")
    var cols = max(answer.cols, 1)
    var item = member_dtype_bytes(answer.dtype)
    var src = Int(answer.data.unsafe_ptr())
    for b in range(count):  # driver-loop: over the blocks (the metric of each)
        out.append(msel_scorer_value_of(prepared, src + b * m * cols * item, answer.dtype, m, cols, ys_at))
    _ = len(kept)  # the answer's bytes were read through their address
    return out^


# ---------------------------------------------------------------- 7 partial_dependence


def _axis(x: Int, n: Int, d: Int, col: Int, categorical: Bool, p0: Float64, p1: Float64,
          resolution: Int) raises -> List[Float64]:
    """`_grid_from_X`'s axis of one feature: its sorted unique values when it is categorical or has fewer than
    grid_resolution of them, else numpy's linspace between its two mquantiles."""
    var values = List[Float64](capacity=max(n, 1))
    var src = _F32P(unsafe_from_address=x)
    for r in range(n):  # native data loop (one column)
        values.append(Float64(src[r * d + col]))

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
    if isclose(lo, hi):
        raise Error("ValueError: percentiles are too close to each other, unable to build the grid. Please choose "
                    + "percentiles that are further apart.")
    return linspace(lo, hi, resolution)


def inspection_partial_dependence(a: _IntP, q: _IntP, f: _F64P) raises -> Int:
    """`partial_dependence(estimator, X, features, *, ...)` (module note): the grid (the cartesian product of each
    feature's axis, the last feature fastest), then the trees' own traversal ('recursion') or for each grid point X
    with the features' columns set to it, the estimator's response (predict for a regressor; predict_proba, else
    decision_function, for a classifier: the second class's column for two classes), averaged over the rows (weighted
    by sample_weight) and kept per row for kind='individual'. Returns the RESULT handle."""
    var x = a[0]
    var n = q[0]
    var d = q[1]
    var weights = a[2]
    var estimator = q[5]
    if estimator == 0:
        raise Error("TypeError: partial_dependence(): estimator is a Mojolearn estimator (a state handle of this "
                    + "library)")
    var entry = member_state_find(estimator)
    if not entry[].record.fitted:
        raise Error("NotFittedError: This " + entry[].record.name + " instance is not fitted yet. Call 'fit' with "
                    + "appropriate arguments before using this estimator.")
    var role = entry[].record.role
    if role != SCHEMA_ESTIMATOR_CLASSIFIER and role != SCHEMA_ESTIMATOR_REGRESSOR:
        raise Error("ValueError: 'estimator' must be a fitted regressor or classifier.")
    var response = q[11]
    var method = q[12]
    var kind = q[13]
    var resolution = q[18]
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
    var pcount = q[15]
    var pct = _F64P(unsafe_from_address=a[4])
    if a[4] == 0 or pcount != 2:
        raise Error("ValueError: 'percentiles' must be a sequence of 2 elements.")
    var p0 = pct[0]
    var p1 = pct[1]
    if not (p0 >= 0.0 and p0 <= 1.0 and p1 >= 0.0 and p1 <= 1.0):
        raise Error("ValueError: 'percentiles' values must be in [0, 1].")
    if p0 >= p1:
        raise Error("ValueError: percentiles[0] must be strictly less than percentiles[1].")
    if resolution <= 1:
        raise Error("ValueError: 'grid_resolution' must be strictly greater than 1.")
    # the features (column numbers) and which of them are categorical
    var nf = q[16]
    if a[5] == 0 or nf < 1 or q[24] == 0:
        raise Error("ValueError: partial_dependence: features are column numbers (an int or a list of ints)")
    var features = List[Int](capacity=nf)
    for i in range(nf):  # small-loop(the features)
        var c = Int(_I64P(unsafe_from_address=a[5])[i])
        if c < 0 or c >= d:
            raise Error("ValueError: all features must be in [0, " + String(d - 1) + "]")
        features.append(c)
    var categorical = List[Bool](length=nf, fill=False)
    var nc = q[17]
    if a[6] != 0 and nc > 0:
        if q[2] == 0:
            raise Error("ValueError: Expected `categorical_features` to be an array-like of boolean, integer, or "
                        + "string. Got float64 instead.")
        var listed = List[Int](capacity=nc)
        for i in range(nc):  # small-loop(the categorical values)
            listed.append(Int(_I64P(unsafe_from_address=a[6])[i]))
        var mask_form = nc == d
        for i in range(nc):  # small-loop(a mask's words are 0 / 1)
            if listed[i] != 0 and listed[i] != 1:
                mask_form = False
        for j in range(nf):  # small-loop(the features)
            if mask_form:
                categorical[j] = listed[features[j]] != 0
            else:
                for i in range(nc):  # small-loop(the categorical columns)
                    if listed[i] == features[j]:
                        categorical[j] = True
    elif a[6] != 0 and nc == 0:
        raise Error("ValueError: Passing an empty list (`[]`) to `categorical_features` is not supported. Use `None` "
                    + "instead to indicate that there are no categorical features.")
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
    # the grid
    var axes = List[List[Float64]]()
    var extents = List[Int]()
    var points = 1
    for j in range(nf):  # driver-loop: over the features (one axis each)
        axes.append(_axis(x, n, d, features[j], categorical[j], p0, p1, resolution))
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
        average = recursion_average(trees, features, grid, points)
        outputs = trees.outputs
        return _answer(axes, extents, outputs, n, kind, average, List[Float64](), True)
    # the predictions, batched over grid points
    var per = max(1, min(points, _BATCH_WORDS // max(n * d, 1)))
    var individual = List[Float64]()
    var keep_rows = kind != 0
    var w = _F32P(unsafe_from_address=weights)
    var total_w = Float64(0.0)
    if weights != 0:
        for r in range(n):  # native data loop (the weights' sum, in row order)
            total_w += Float64(w[r])
        if total_w == 0.0:
            raise Error("ZeroDivisionError: Weights sum to zero, can't be normalized")
    var feats_at = Int(features.unsafe_ptr())
    var grid_at = Int(grid.unsafe_ptr())
    var first = 0
    while first < points:  # driver-loop: over the batches of grid points (one estimator call each)
        var count = min(per, points - first)
        var stacked = List[Float32](length=max(count * n * d, 1), fill=0.0)
        var st_at = Int(stacked.unsafe_ptr())
        var g0 = first

        def build(gi: Int) {imm st_at, imm x, imm n, imm d, imm feats_at, imm grid_at, imm nf, imm g0}:
            var src = _F32P(unsafe_from_address=x)
            var dst = _F32P(unsafe_from_address=st_at + gi * n * d * 4)
            var feats = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=feats_at)
            var gp = _F64P(unsafe_from_address=grid_at)
            for r in range(n):  # native data loop (one grid point's rows)
                for c in range(d):  # native data loop (one row's columns)
                    dst[r * d + c] = src[r * d + c]
                for j in range(nf):  # small-loop(the features)
                    dst[r * d + feats[j]] = Float32(gp[(g0 + gi) * nf + j])

        host_parallelize(build, count)
        var call = MemberCall(entry[].plan.route, entry[].state)
        call.x = MemberMatrix(st_at, count * n, d, MEMBER_F32)
        call.flags = 0
        if query >= 0:
            call.flags = MEMBER_FAMILY_QUERY
            call.block = query
        var kept = List[ResultArray]()
        member_host_call_result(entry[].plan, entry[].record, op, call, List[String](), List[SchemaValue](), kept)
        if len(kept) == 0 or kept[0].rows != count * n:
            raise Error("RuntimeError: mojolearn core: " + e.name + " answered no response for partial_dependence")
        var cols = max(kept[0].cols, 1)
        var wide = List[Float64](length=max(count * n * cols, 1), fill=0.0)
        member_convert(Int(kept[0].data.unsafe_ptr()), kept[0].dtype, cols, Int(wide.unsafe_ptr()), MEMBER_F64,
                       count * n, cols, False)
        _ = len(kept)
        _ = len(stacked)
        var binary = role == SCHEMA_ESTIMATOR_CLASSIFIER and op == MEMBER_OP_PREDICT_PROBA and cols == 2
        var take = 1 if binary else 0
        var outs = 1 if binary else cols
        if outputs == 0:
            outputs = outs
            average = List[Float64](length=outputs * points, fill=0.0)
            if keep_rows:
                individual = List[Float64](length=outputs * n * points, fill=0.0)
        var wide_at = Int(wide.unsafe_ptr())
        var avg_at = Int(average.unsafe_ptr())
        var ind_at = Int(individual.unsafe_ptr())
        var divisor = total_w if weights != 0 else Float64(n)
        var nout = outputs

        def mean(gi: Int) {imm wide_at, imm avg_at, imm ind_at, imm weights, imm keep_rows, imm n, imm cols, imm take,
                           imm nout, imm points, imm first, imm divisor}:
            # np.average over one grid point's rows, in row order (pinned products); its rows kept for 'individual'
            var src = _F64P(unsafe_from_address=wide_at)
            var avg = _F64P(unsafe_from_address=avg_at)
            var ind = _F64P(unsafe_from_address=ind_at)
            var wt = _F32P(unsafe_from_address=weights)
            var g = first + gi
            for o in range(nout):  # small-loop(the outputs)
                var total = Float64(0.0)
                for r in range(n):  # native data loop (one grid point's rows, in order)
                    var v = src[(gi * n + r) * cols + take + o]
                    if weights != 0:
                        total += identical_mul64(Float64(wt[r]), v)
                    else:
                        total += v
                    if keep_rows:
                        ind[(o * n + r) * points + g] = v
                avg[o * points + g] = total / divisor

        host_parallelize(mean, count)
        _ = len(wide)
        first += count
    _ = len(features)
    _ = len(grid)
    return _answer(axes, extents, outputs, n, kind, average, individual, False)


def _answer(axes: List[List[Float64]], extents: List[Int], outputs: Int, n: Int, kind: Int, average: List[Float64],
            individual: List[Float64], recursion: Bool) raises -> Int:
    """partial_dependence's RESULT (module note): the grid's axes, then the average and / or the rows' responses.
    `recursion`: the trees were traversed and no row was predicted (which part the notice names)."""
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
    if recursion:
        _host_ran(fields, String("inspection.partial_dependence"), String("the trees' weighted traversal"),
                  String("it reads the fitted trees' nodes, which it takes as host arrays"))
    else:
        _host_ran(fields, String("inspection.partial_dependence"),
                  String("making the copies of X at the grid's points and averaging the responses"),
                  String("the estimator reads its rows from host memory; the predictions run on its own device"))
    return result_mint(-1, fields^)
