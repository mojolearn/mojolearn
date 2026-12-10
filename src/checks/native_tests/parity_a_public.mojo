# SPDX-License-Identifier: Apache-2.0
"""The public call path the parity_a_* public suites share (lane checks-a, 2026-12-09; helper module, no `main`).

Every behaviour these suites check is reached the way a caller reaches it: an estimator made BY NAME from named
values (mojo_api/member.mojo `Member`, the C root's construction by name, `member_state_new_named`) or a typed
estimator of mojo_api/estimators_generated.mojo over it, and a public function called by its path
(mojo_api/functions.mojo `function_id` / `function_call`, the C library's mojolearn_function_call body). So the
words compared are the core's own, the same every language adapter shows.

A Mojo API call is one call at a time per process (mojo_api/functions.mojo "THREADS"): the suites run their cases
with `check_cases_serial`.

Fixtures are small fixed inputs built here (no generator): `blobs` two separated groups, `line` y = 1 + 2 x0 - 3 x1,
`pseudo` a fixed linear-congruential draw in [-1, 1) (the same values on every column: integer arithmetic only).

THE META FORMS (run 3): a nested estimator is its ESTIMATOR value (`Member.estimator_value`); a list of named
estimators (VotingRegressor's `estimators`) is an ESTIMATOR_LIST value whose nested descriptions are resolved here as
the C library resolves its handles (`est_list`: core/member_state_ops.mojo `member_state_nested_of`, as
checks/native_tests/conformal_member_check.mojo does for one); a search's param_grid is a TREE value
(mojo_api/member.mojo `TreeValue`: one dict of one key, `grid_reals` / `grid_ints` / `grid_texts`), read by the core at
construction (core/member_host_params.mojo `_take_grids`); explicit folds are `FoldPairs` (`every_fold`: train = test =
every row, the old tests' one-split "member" search); a meta-estimator's handle-valued RESULT attributes (estimators_,
estimator_, best_estimator_) are read by the core's one body (core/seam_meta.mojo `seam_meta_admit_result`, the C
mojolearn_estimator_result's) as NEW states owned here (`meta_state`, `meta_count`).
"""
from mojo_api.member import Member, TreeValue, FoldPairs, NamedOutputs, f32_matrix, apply_float64
from mojo_api.functions import FunctionArray, FunctionOutputs, function_id, function_call
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_NONE, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_ESTIMATOR_LIST
from core.member_state_ops import member_state_nested_of
from core.member_abi import MemberMatrix, MemberCall, MEMBER_F32, MEMBER_F64, MEMBER_I64, MEMBER_OP_PREDICT, MEMBER_FAMILY_QUERY
from core.member_labels import MEMBER_CLASSES_GIVEN
from core.member_host_door import member_host_call
from core.seam_meta import seam_meta_admit_result
from core.result_store import ResultArray, result_copy


def has(text: String, word: String) -> Bool:
    """`word` occurs in `text` (refusal texts are compared by their words, never by their class prefix alone)."""
    return text.find(word) >= 0


def expect_words(problem: String, word: String, what: String) raises:
    """Raise naming `what` when `problem` is empty or does not carry `word`."""
    if problem.byte_length() == 0:
        raise Error(what + ": admitted, expected a refusal carrying \"" + word + "\"")
    if not has(problem, word):
        raise Error(what + ": refused in other words: \"" + problem + "\" (expected \"" + word + "\")")


def expect_none(problem: String, what: String) raises:
    """Raise naming `what` when `problem` is a refusal."""
    if problem.byte_length() > 0:
        raise Error(what + ": refused: " + problem)


def new_refusal(estimator: String, keys: List[String], values: List[SchemaValue]) -> String:
    """The construction refusal of `estimator` made by name from (keys, values), "" when it is made."""
    try:
        var made = Member(estimator, keys.copy(), values.copy())
        _ = made.family()
    except problem:
        return String(problem)
    return String("")


def one_key(key: String) -> List[String]:
    var keys: List[String] = [key]
    return keys^


def one_value(var value: SchemaValue) -> List[SchemaValue]:
    var values = List[SchemaValue]()
    values.append(value^)
    return values^


def call_refusal(path: String, keys: List[String], values: List[SchemaValue], array_keys: List[String],
                 arrays: List[FunctionArray]) -> String:
    """The refusal of one call of the public function at `path`, "" when it answers."""
    try:
        var answer = function_call(function_id(path), keys, values, array_keys, arrays)
        _ = len(answer.names)
    except problem:
        return String(problem)
    return String("")


def call(path: String, keys: List[String], values: List[SchemaValue], array_keys: List[String],
         arrays: List[FunctionArray]) raises -> FunctionOutputs:
    """One call of the public function at `path` (its id resolved per call: a check makes a few calls)."""
    return function_call(function_id(path), keys, values, array_keys, arrays)


def is_none(value: SchemaValue) -> Bool:
    return value.kind == SCHEMA_VALUE_NONE


def is_text(value: SchemaValue, word: String) -> Bool:
    return value.kind == SCHEMA_VALUE_TEXT and value.text == word


def blobs_x() -> List[Float32]:
    """12 rows x 2: rows 0-5 near (0, 0), rows 6-11 near (10, 10) (fixed offsets, no generator)."""
    var x = List[Float32](length=24, fill=0.0)
    for i in range(12):  # small-loop(fixture rows)
        var base = Float32(0.0) if i < 6 else Float32(10.0)
        x[i * 2] = base + Float32((i * 7) % 5) * Float32(0.1)
        x[i * 2 + 1] = base + Float32((i * 3) % 4) * Float32(0.1)
    return x^


def blobs_codes() -> List[Int32]:
    """The class codes of `blobs_x`: 0 for rows 0-5, 1 for rows 6-11."""
    var y = List[Int32](length=12, fill=0)
    for i in range(6, 12):  # small-loop(fixture rows)
        y[i] = 1
    return y^


def blobs_codes3() -> List[Int32]:
    """Three classes over `blobs_x`: 0 rows 0-5, 1 rows 6-8, 2 rows 9-11."""
    var y = blobs_codes()
    for i in range(9, 12):  # small-loop(fixture rows)
        y[i] = 2
    return y^


def line_x() -> List[Float32]:
    """8 rows x 2 (x0 = i, x1 = (i * 3) % 5)."""
    var x = List[Float32](length=16, fill=0.0)
    for i in range(8):  # small-loop(fixture rows)
        x[i * 2] = Float32(i)
        x[i * 2 + 1] = Float32((i * 3) % 5)
    return x^


def line_y() -> List[Float32]:
    """y = 1 + 2 x0 - 3 x1 over `line_x` (exact in float32)."""
    var x = line_x()
    var y = List[Float32](length=8, fill=0.0)
    for i in range(8):  # small-loop(fixture rows)
        y[i] = Float32(1.0) + Float32(2.0) * x[i * 2] - Float32(3.0) * x[i * 2 + 1]
    return y^


def same_bytes(a: List[UInt8], b: List[UInt8]) -> Bool:
    if len(a) != len(b):
        return False
    for i in range(len(a)):  # small-loop(a small model file's bytes)
        if a[i] != b[i]:
            return False
    return True


def same_f32(a: List[Float32], b: List[Float32]) -> Bool:
    """Bit-equal float32 lists (NaN compares by its bits)."""
    if len(a) != len(b):
        return False
    for i in range(len(a)):  # small-loop(a small output)
        if a[i] != b[i] and not (a[i] != a[i] and b[i] != b[i]):
            return False
    return True


def same_i32(a: List[Int32], b: List[Int32]) -> Bool:
    if len(a) != len(b):
        return False
    for i in range(len(a)):  # small-loop(a small output)
        if a[i] != b[i]:
            return False
    return True


def same_f64(a: List[Float64], b: List[Float64]) -> Bool:
    """Bit-equal float64 lists (NaN compares by its bits)."""
    if len(a) != len(b):
        return False
    for i in range(len(a)):  # small-loop(a small output)
        if a[i] != b[i] and not (a[i] != a[i] and b[i] != b[i]):
            return False
    return True


def near_f64(a: List[Float64], b: List[Float64], tol: Float64) -> Bool:
    """Equal lengths and every |a - b| <= tol (a tolerance only where the old test stated one)."""
    if len(a) != len(b):
        return False
    for i in range(len(a)):  # small-loop(a small output)
        if not (abs(a[i] - b[i]) <= tol):
            return False
    return True


# ---- run 3: fixtures and the meta forms (module note)


def pseudo(n: Int, seed: Int) -> List[Float32]:
    """`n` fixed values in [-1, 1): a 64-bit linear-congruential draw (Knuth's MMIX constants) of seed `seed`, its
    top 24 bits scaled (exact in float32; integer arithmetic only, so every column draws the same values)."""
    var out = List[Float32](length=n, fill=0.0)
    var s = UInt64(seed) * UInt64(2654435761) + UInt64(12345)
    for i in range(n):  # small-loop(fixture values)
        s = s * UInt64(6364136223846793005) + UInt64(1442695040888963407)
        var top = Int((s >> 40) & UInt64(0xFFFFFF))
        out[i] = Float32(top) / Float32(8388608.0) - Float32(1.0)
    return out^


def take_cols(x: List[Float32], rows: Int, cols: Int, keep: List[Int]) -> List[Float32]:
    """The columns `keep` of a rows x cols row-major matrix, in order."""
    var out = List[Float32](capacity=rows * len(keep))
    for i in range(rows):  # small-loop(fixture rows)
        for j in range(len(keep)):  # small-loop(kept columns)
            out.append(x[i * cols + keep[j]])
    return out^


def take_rows(x: List[Float32], cols: Int, keep: List[Int]) -> List[Float32]:
    """The rows `keep` of a row-major matrix of `cols` columns, in order."""
    var out = List[Float32](capacity=len(keep) * cols)
    for i in range(len(keep)):  # small-loop(fixture rows)
        for j in range(cols):  # small-loop(columns)
            out.append(x[keep[i] * cols + j])
    return out^


def take_f64(y: List[Float64], keep: List[Int]) -> List[Float64]:
    var out = List[Float64](capacity=len(keep))
    for i in range(len(keep)):  # small-loop(fixture rows)
        out.append(y[keep[i]])
    return out^


def codes_f64(codes: List[Int32]) -> List[Float64]:
    var y = List[Float64](capacity=len(codes))
    for i in range(len(codes)):  # small-loop(fixture rows)
        y.append(Float64(codes[i]))
    return y^


def fit_y(mut m: Member, x: List[Float32], rows: Int, cols: Int, y: List[Float64], y_rows: Int, y_cols: Int) raises:
    """Fit `m` on X (rows x cols) and y AS GIVEN (y_rows x y_cols float64; empty: no y), the core routing y by the fit
    method's schema (MEMBER_CLASSES_GIVEN), as a caller's labels arrive."""
    var ym = MemberMatrix()
    if len(y) > 0:
        ym = MemberMatrix(Int(y.unsafe_ptr()), y_rows, y_cols, MEMBER_F64)
    m.fit(f32_matrix(x, rows, cols, "X"), ym, MemberMatrix(), MEMBER_CLASSES_GIVEN)
    _ = len(y)  # viewed by the fit above (AGENTS.md part 6)


def fit_w(mut m: Member, x: List[Float32], rows: Int, cols: Int, y: List[Float64], w: List[Float32]) raises:
    """`fit_y` with sample weights `w` (rows float32)."""
    m.fit(f32_matrix(x, rows, cols, "X"), MemberMatrix(Int(y.unsafe_ptr()), rows, 1, MEMBER_F64),
          MemberMatrix(Int(w.unsafe_ptr()), rows, 1, MEMBER_F32), MEMBER_CLASSES_GIVEN)
    _ = len(y)
    _ = len(w)


def fit_refused(mut m: Member, x: List[Float32], rows: Int, cols: Int, y: List[Float64], y_rows: Int,
                y_cols: Int) -> String:
    """The refusal of `fit_y`, "" when it fits."""
    try:
        fit_y(m, x, rows, cols, y, y_rows, y_cols)
    except problem:
        return String(problem)
    return String("")


def made(estimator: String, keys: List[String], values: List[SchemaValue]) raises -> Member:
    """`Member(estimator, keys, values)` with copies of the caller's lists (they stay usable)."""
    return Member(estimator, keys.copy(), values.copy())


def plain(estimator: String) raises -> Member:
    """An estimator of its defaults."""
    return Member(estimator, List[String](), List[SchemaValue]())


def predict64(mut m: Member, x: List[Float32], rows: Int, cols: Int) raises -> List[Float64]:
    """predict(X) as float64 (the core widens a float32 or label output once)."""
    return apply_float64(m, MEMBER_OP_PREDICT, x, rows, cols)


def est_list(handles: List[Int], names: List[String]) -> SchemaValue:
    """An ESTIMATOR_LIST value of the states `handles` (scikit-learn's [(name, estimator), ...]; `names` empty: an
    unnamed list), each nested description resolved as the C library resolves a caller's handle (module note)."""
    var hs = List[Int64](capacity=len(handles))
    for i in range(len(handles)):  # small-loop(the listed estimators)
        hs.append(Int64(handles[i]))
    var v = SchemaValue(SCHEMA_VALUE_ESTIMATOR_LIST, hs^, names.copy())
    for i in range(len(handles)):  # small-loop(the listed estimators)
        v.nested.append(member_state_nested_of(Int64(handles[i])))
    return v^


def grid_reals(key: String, candidates: List[Float64]) -> SchemaValue:
    """param_grid {key: [candidates...]} as a TREE value."""
    var t = TreeValue()
    t.dict(1)
    t.text_value(key)
    t.list(len(candidates))
    for i in range(len(candidates)):  # small-loop(the candidates)
        t.real(candidates[i])
    return t.value()


def grid_ints(key: String, candidates: List[Int]) -> SchemaValue:
    """param_grid {key: [candidates...]} of ints as a TREE value."""
    var t = TreeValue()
    t.dict(1)
    t.text_value(key)
    t.list(len(candidates))
    for i in range(len(candidates)):  # small-loop(the candidates)
        t.integer(candidates[i])
    return t.value()


def grid_texts(key: String, candidates: List[String]) -> SchemaValue:
    """param_grid {key: [candidates...]} of texts as a TREE value."""
    var t = TreeValue()
    t.dict(1)
    t.text_value(key)
    t.list(len(candidates))
    for i in range(len(candidates)):  # small-loop(the candidates)
        t.text_value(candidates[i])
    return t.value()


def grid_bools(key: String, candidates: List[Bool]) -> SchemaValue:
    """param_grid {key: [candidates...]} of bools as a TREE value."""
    var t = TreeValue()
    t.dict(1)
    t.text_value(key)
    t.list(len(candidates))
    for i in range(len(candidates)):  # small-loop(the candidates)
        t.boolean(candidates[i])
    return t.value()


def every_fold(n: Int) raises -> FoldPairs:
    """cv=[(every, every)]: one explicit fold whose train and test rows are every row (keep it alive past the fit)."""
    var every = List[Int](capacity=n)
    for i in range(n):  # small-loop(fixture rows)
        every.append(i)
    var trains = List[List[Int]]()
    trains.append(every.copy())
    var tests = List[List[Int]]()
    tests.append(every^)
    return FoldPairs(trains, tests)


def folds_of(n: Int, tests: List[List[Int]]) raises -> FoldPairs:
    """Explicit folds: fold k tests the rows `tests[k]` and trains on every other row of 0 .. n-1, in order."""
    var trains = List[List[Int]]()
    for k in range(len(tests)):  # small-loop(the folds)
        trains.append(complement(n, tests[k]))
    return FoldPairs(trains, tests)


def complement(n: Int, rows: List[Int]) -> List[Int]:
    """The rows of 0 .. n-1 not in `rows`, in order."""
    var out = List[Int]()
    for i in range(n):  # small-loop(fixture rows)
        var inside = False
        for j in range(len(rows)):  # small-loop(a fold's rows)
            if rows[j] == i:
                inside = True
        if not inside:
            out.append(i)
    return out^


def _meta_handles(m: Member, name: String) raises -> List[Int]:
    """The NEW states of a meta-estimator's handle-valued RESULT attribute `name`, as minted handles (each must be
    owned by a Member at once: `meta_state` / `meta_count`)."""
    var arrays = seam_meta_admit_result(m.entry, name)
    var out = List[Int]()
    for k in range(len(arrays)):  # small-loop(the RESULT's fields)
        if arrays[k].name == name and arrays[k].dtype == MEMBER_I64:
            var words = List[Int64](length=arrays[k].count(), fill=0)
            if len(words) > 0:
                result_copy(arrays[k], Int(words.unsafe_ptr()), len(words) * 8, MEMBER_I64)
            for j in range(len(words)):  # small-loop(the members)
                out.append(Int(words[j]))
    return out^


def meta_state(m: Member, name: String, item: Int) raises -> Member:
    """Item `item` of `name` (estimators_[item]; 0 for the one estimator_ / best_estimator_) as a fitted Member this
    caller owns; the other minted states are freed here."""
    var hs = _meta_handles(m, name)
    for j in range(len(hs)):  # small-loop(the members)
        if j != item:
            var drop = Member(minted=hs[j])
            _ = drop.handle
    if item < 0 or item >= len(hs):
        raise Error(name + " has " + String(len(hs)) + " items, asked item " + String(item))
    return Member(minted=hs[item])


def meta_count(m: Member, name: String) raises -> Int:
    """The item count of `name` (each minted state freed again)."""
    var hs = _meta_handles(m, name)
    for j in range(len(hs)):  # small-loop(the members)
        var drop = Member(minted=hs[j])
        _ = drop.handle
    return len(hs)


def bools_of(m: Member, name: String) raises -> List[Bool]:
    """A BOOL-as-float attribute (RFE's support_) as Bools."""
    var v = m.attribute_as_f64(name)
    var out = List[Bool](capacity=len(v))
    for i in range(len(v)):  # small-loop(the features)
        out.append(v[i] != 0.0)
    return out^


def ints_of(m: Member, name: String) raises -> List[Int]:
    """An integer attribute (RFE's ranking_) as Ints."""
    var v = m.attribute_as_f64(name)
    var out = List[Int](capacity=len(v))
    for i in range(len(v)):  # small-loop(the features)
        out.append(Int(v[i]))
    return out^


def eliminate(estimator: String, keys: List[String], values: List[SchemaValue], getter: String, x: List[Float32],
              rows: Int, cols: Int, y: List[Float64], keep: Int, w: List[Float32]) raises -> Tuple[List[Bool], List[Int]]:
    """scikit-learn's RFE with step=1 WRITTEN OUT over the estimator's own fitted attribute `getter` (its definition,
    sklearn/feature_selection/_rfe.py: fit on the supported columns, importance = the attribute squared and summed over
    its rows, drop the smallest, ties to the lowest column; every eliminated column's rank grows by one each round).
    `w` empty: unweighted fits. Each round's fit is a fresh estimator made by name."""
    var support = List[Bool](length=cols, fill=True)
    var ranking = List[Int](length=cols, fill=1)
    var left = cols
    while left > keep:  # small-loop(the elimination rounds)
        var kept = List[Int]()
        for c in range(cols):  # small-loop(the features)
            if support[c]:
                kept.append(c)
        var sub = take_cols(x, rows, cols, kept)
        var est = made(estimator, keys, values)
        if len(w) > 0:
            fit_w(est, sub, rows, len(kept), y, w)
        else:
            fit_y(est, sub, rows, len(kept), y, rows, 1)
        var a = est.attribute_as_f64(getter)
        var per = len(a) // len(kept)
        var weakest = 0
        var low = Float64(0.0)
        for i in range(len(kept)):  # small-loop(the kept features)
            var s = Float64(0.0)
            for r in range(per):  # small-loop(the attribute's rows)
                s += a[r * len(kept) + i] * a[r * len(kept) + i]
            if i == 0 or s < low:
                low = s
                weakest = i
        support[kept[weakest]] = False
        left -= 1
        for c in range(cols):  # small-loop(the features)
            if not support[c]:
                ranking[c] += 1
    return (support^, ranking^)


# ---- run 4: arrays of any rank through an ADMIT method (a layer's forward / backward, a block's step)


struct NdArg(Copyable, Movable):
    """One array of an admit method's ARRAY BLOCK: its first element's address, its shape (any rank) and its dtype
    word. `data` 0 with shape [0, 0]: an absent optional array (as mojo_api/member.mojo `_admit` passes
    `MemberMatrix()`). The caller keeps the elements alive past the call (names them again, AGENTS.md part 6)."""

    var data: Int
    var shape: List[Int]
    var dtype: Int

    def __init__(out self, data: Int, var shape: List[Int], dtype: Int):
        self.data = data
        self.shape = shape^
        self.dtype = dtype


def nd_f32(values: List[Float32], shape: List[Int]) -> NdArg:
    return NdArg(Int(values.unsafe_ptr()), shape.copy(), MEMBER_F32)


def nd_i64(values: List[Int64], shape: List[Int]) -> NdArg:
    return NdArg(Int(values.unsafe_ptr()), shape.copy(), MEMBER_I64)


def nd_absent() -> NdArg:
    var zero: List[Int] = [0, 0]
    return NdArg(0, zero^, MEMBER_F32)


def admit_nd(mut m: Member, operation: Int, query: Int, keys: List[String], values: List[SchemaValue],
             args: List[NdArg], word_outputs: Int, mut words: List[Int64]) raises -> NamedOutputs:
    """`admit_flags` whose first `word_outputs` outputs are each one int64 word (a tensor id)."""
    var flags = List[Bool](length=word_outputs, fill=True)
    return admit_flags(m, operation, query, keys, values, args, flags, words)


def admit_flags(mut m: Member, operation: Int, query: Int, keys: List[String], values: List[SchemaValue],
                args: List[NdArg], word_flags: List[Bool], mut words: List[Int64]) raises -> NamedOutputs:
    """An ADMIT call (mojo_api/member.mojo `Member._admit`, the C entry's array block, capi `_block_into`) whose arrays
    may be of any rank (`_admit` lays out ranks 1 and 2 only: a Conv2d's (n, c, h, w), a Mamba block's (b, l, d)):
    pointers, int64 ranks, int64 dtype words and the addresses of int64 row-major shapes, each list built once and
    named again after the call; output k is one int64 word (a tensor id, an int) written into `words[k]` when
    `word_flags[k]` (every other output's dst is NULL, as `_admit`); the RESULT's fields and the call's value returned,
    through the core's one body (core/member_host_door.mojo `member_host_call`). A call that makes NEW states:
    `admit_core` (its `made`)."""
    var made = List[Int]()
    return admit_core(m, operation, query, keys, values, args, word_flags, words, made)


def admit_core(mut m: Member, operation: Int, query: Int, keys: List[String], values: List[SchemaValue],
               args: List[NdArg], word_flags: List[Bool], mut words: List[Int64],
               mut made: List[Int]) raises -> NamedOutputs:
    """`admit_flags` that also answers the NEW states the call made, as `Member._admit` does: `made[2 k]` the k-th
    state's member handle (0: none), `made[2 k + 1]` its kind (adopt with `Member.adopt_made`)."""
    return admit_impl(m, operation, query, keys, values, args, List[String](), word_flags, words, made)


def admit_named(mut m: Member, operation: Int, query: Int, keys: List[String], values: List[SchemaValue],
                args: List[NdArg], array_keys: List[String], word_flags: List[Bool],
                mut words: List[Int64]) raises -> NamedOutputs:
    """`admit_flags` with the caller's NAMES for its array block (C54 "named": an imported program's inputs by name),
    passed as call.array_keys (NUL-ended, as `Member._admit`)."""
    var made = List[Int]()
    return admit_impl(m, operation, query, keys, values, args, array_keys, word_flags, words, made)


def admit_impl(mut m: Member, operation: Int, query: Int, keys: List[String], values: List[SchemaValue],
               args: List[NdArg], array_keys: List[String], word_flags: List[Bool], mut words: List[Int64],
               mut made: List[Int]) raises -> NamedOutputs:
    """The one body of `admit_flags` / `admit_core` / `admit_named`."""
    var word_outputs = len(word_flags)
    var call = MemberCall(m.entry[].plan.route, m.entry[].state)
    call.flags = 0
    if query >= 0:
        call.flags = MEMBER_FAMILY_QUERY
        call.block = query
    var n = len(args)
    var ptrs = List[Int](length=n + 1, fill=0)
    var ranks = List[Int64](length=n + 1, fill=0)
    var dtypes = List[Int64](length=n + 1, fill=0)
    var extents = List[Int64]()
    var starts = List[Int](length=n + 1, fill=0)
    for k in range(n):  # small-loop(the method's arrays: a few)
        ptrs[k] = args[k].data
        ranks[k] = Int64(len(args[k].shape))
        dtypes[k] = Int64(args[k].dtype)
        starts[k] = len(extents)
        for j in range(len(args[k].shape)):  # small-loop(the array's rank)
            extents.append(Int64(args[k].shape[j]))
    var one_at = len(extents)
    extents.append(1)  # the one-element shape of a word output
    # every address below is taken after `extents` is full (no growth afterwards)
    var shapes = List[Int](length=n + 1, fill=0)
    for k in range(n):  # small-loop(the method's arrays)
        shapes[k] = Int(extents.unsafe_ptr()) + 8 * starts[k]
    words = List[Int64](length=word_outputs + 1, fill=0)
    var dsts = List[Int](length=word_outputs + 1, fill=0)
    var dst_ranks = List[Int64](length=word_outputs + 1, fill=1)
    var dst_dtypes = List[Int64](length=word_outputs + 1, fill=Int64(MEMBER_I64))
    var dst_shapes = List[Int](length=word_outputs + 1, fill=0)
    for k in range(word_outputs):  # small-loop(the method's outputs)
        if word_flags[k]:
            dsts[k] = Int(words.unsafe_ptr()) + 8 * k
            dst_shapes[k] = Int(extents.unsafe_ptr()) + 8 * one_at
    if n > 0:
        call.arrays = Int(ptrs.unsafe_ptr())
        call.array_count = n
        call.array_ranks = Int(ranks.unsafe_ptr())
        call.array_shapes = Int(shapes.unsafe_ptr())
        call.array_dtypes = Int(dtypes.unsafe_ptr())
    if word_outputs > 0:
        call.dsts = Int(dsts.unsafe_ptr())
        call.dst_count = word_outputs
        call.dst_ranks = Int(dst_ranks.unsafe_ptr())
        call.dst_shapes = Int(dst_shapes.unsafe_ptr())
        call.dst_dtypes = Int(dst_dtypes.unsafe_ptr())
    var key_bytes = List[UInt8]()
    var key_offsets = List[Int](capacity=len(array_keys))
    for k in range(len(array_keys)):  # small-loop(the caller's array names)
        key_offsets.append(len(key_bytes))
        var raw = array_keys[k].as_bytes()
        for b in range(len(raw)):  # small-loop(a name's bytes)
            key_bytes.append(raw[b])
        key_bytes.append(0)
    var key_ptrs = List[Int](capacity=len(array_keys))
    for k in range(len(array_keys)):  # small-loop(the addresses, after `key_bytes` is full)
        key_ptrs.append(Int(key_bytes.unsafe_ptr()) + key_offsets[k])
    if len(array_keys) > 0:
        call.array_keys = Int(key_ptrs.unsafe_ptr())
    var kept = List[ResultArray]()
    member_host_call(m.entry[].plan, m.entry[].record, operation, call, keys, values, MemberMatrix(), kept)
    # (read through their addresses during the call: named again, AGENTS.md part 6)
    _ = len(key_bytes) + len(key_offsets) + len(key_ptrs)
    _ = len(ptrs) + len(ranks) + len(dtypes) + len(extents) + len(starts) + len(shapes)
    _ = len(dsts) + len(dst_ranks) + len(dst_dtypes) + len(dst_shapes) + len(words) + len(args)
    made = [call.out_state, call.out_state_kind]
    if call.out_states != 0:
        var pairs = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=call.out_states)
        for k in range(call.out_state_count):  # small-loop(the call's later new states: a few)
            made.append(Int(pairs[2 * k + 1]))
            made.append(Int(pairs[2 * k]))
    return NamedOutputs(call.value, kept^)


def admit_simple(mut m: Member, query: Int, args: List[NdArg]) raises -> NamedOutputs:
    """`admit_nd` of a PREDICT-op method with no keywords and no word outputs (a layer's forward / backward)."""
    var words = List[Int64]()
    return admit_nd(m, MEMBER_OP_PREDICT, query, List[String](), List[SchemaValue](), args, 0, words)


def admit_refusal(mut m: Member, query: Int, args: List[NdArg]) -> String:
    """The refusal of `admit_simple`, "" when it answers."""
    try:
        var r = admit_simple(m, query, args)
        _ = len(r.fields)
    except problem:
        return String(problem)
    return String("")


def fields_bytes(r: NamedOutputs) -> List[List[UInt8]]:
    """Every RESULT field's bytes, in order (a repeat compare: same names, same bytes)."""
    var out = List[List[UInt8]]()
    for k in range(len(r.fields)):  # small-loop(the result's fields)
        out.append(r.fields[k].data.copy())
    return out^


def same_byte_lists(a: List[List[UInt8]], b: List[List[UInt8]]) -> Bool:
    if len(a) != len(b):
        return False
    for k in range(len(a)):  # small-loop(the compared arrays)
        if not same_bytes(a[k], b[k]):
            return False
    return True


def field_shape(r: NamedOutputs, name: String) -> List[Int]:
    """The shape of field `name` ([] when absent): `shape` when the core wrote it, else (rows, cols) by rank."""
    var k = r.index(name)
    if k < 0:
        return List[Int]()
    if len(r.fields[k].shape) > 0:
        return r.fields[k].shape.copy()
    if r.fields[k].rank == 0:
        return List[Int]()
    if r.fields[k].rank == 1:
        var one: List[Int] = [r.fields[k].rows]
        return one^
    var two: List[Int] = [r.fields[k].rows, r.fields[k].cols]
    return two^


def shape_is(got: List[Int], want: List[Int]) -> Bool:
    if len(got) != len(want):
        return False
    for i in range(len(got)):  # small-loop(a rank)
        if got[i] != want[i]:
            return False
    return True


def ints2(a: Int, b: Int) -> List[Int]:
    var out: List[Int] = [a, b]
    return out^


def ints3(a: Int, b: Int, c: Int) -> List[Int]:
    var out: List[Int] = [a, b, c]
    return out^


def ints4(a: Int, b: Int, c: Int, d: Int) -> List[Int]:
    var out: List[Int] = [a, b, c, d]
    return out^


def keys_of(a: String) -> List[String]:
    var out: List[String] = [a]
    return out^


def kv_add(mut keys: List[String], mut values: List[SchemaValue], key: String, var value: SchemaValue):
    keys.append(key)
    values.append(value^)


def text_bytes(text: String) -> List[UInt8]:
    """`text`'s UTF-8 bytes (a fixture file's content)."""
    var raw = text.as_bytes()
    var out = List[UInt8](capacity=len(raw))
    for i in range(len(raw)):  # small-loop(a small fixture text)
        out.append(raw[i])
    return out^
