# SPDX-License-Identifier: Apache-2.0
"""A METHOD CALL'S ARGUMENT FORMS, DECIDED BY THE CORE (lane core-params, 2026-12-07; docs/plans/NOT_IN_CORE_2026-12-07.md
rows 26, 27). The generated Python adapter decided three things about a method's arguments that its schema describes
(tools/ops/adapter_templates/python_template.py :1240-1271, :1429-1435):

  row 26  "python_input_alias" (PLSRegression.fit(X, y=None, Y=None)): Y is another name of y; the input's own name
          wins when both are given (the old door's rule, bindings/mojolearn/_decomp_pls.py:240)
          "python_flags" (GaussianProcessRegressor.predict(X, return_std=False), RFE.get_support(indices=False)): a
          flag set selects ANOTHER method, whose outputs answer in Python's order; two flags set are refused in the
          schema's "exclusive" words; a flag whose method the library does not offer is refused in words
  row 27  "python_block_keywords" (Session.vjp_if(..., seeds=[...]), Session.fit(..., targets=None)): a keyword's arrays
          are appended to the method's array block; a param named by its "flag" is whether it was given, one named by
          its "count" its list's length

Now the adapter passes what it was given, as it was given (an alias as the named ARRAY keyword of its own name; a flag
as the named BOOL keyword; a block keyword's arrays as NAMED entries of the call's array block), and the core decides:

  member_call_flag_choice(e, method, names, methods, exclusive, keys, values) -> the method index to run (the flagged
                                       method, or `method` itself), refused in the schema's and Python's words
  member_call_alias(names, targets, mut call, keys, values)
                                       an alias keyword given as the named ARRAY of its own name becomes the input it
                                       names (y) when the input itself is not given; a view of the value, no copy
  member_call_exog(e, operation, query, fit, mut call, mut keys, mut values, mut held)
                                       a method declaring the `exog` input takes the named ARRAY "exog" as X (its
                                       float32 words, laid out by the member); lane runtime-decisions
  member_call_block_keywords(items, flags, counts, block_names, mut keys, mut values)
                                       each block keyword's flag (given) and count (its arrays) derived from the named
                                       block, appended as the method's named values

The schema facts each function reads are passed in (WIRING: SchemaMethod gains them from the generator), so this module
compiles alone. Cost: once per call of a method that HAS such a form, over its few names; a method without one pays
nothing (the caller tests one list length). Serial by nature: one call's arguments.
"""
from core.member_schema_types import (
    SchemaValue, SchemaEstimator, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_TEXT,
    SCHEMA_VALUE_NONE, SCHEMA_VALUE_ARRAY, SCHEMA_VALUE_ESTIMATOR, SCHEMA_VALUE_ESTIMATOR_LIST,
)
from core.member_schema_types import SCHEMA_INPUT_EXOG  # lane runtime-decisions: member_call_exog
from core.member_schema_types import SCHEMA_DTYPE_TEXT  # lane core8: THE LABEL SETS' TEXT labels
from core.member_schema_types import SCHEMA_VALUE_NUMBERS, SchemaMethod  # audit runtime-decisions: member_call_columns
from core.abi.abi_core import MemberCall, MemberMatrix
from core.member_dtypes import MEMBER_F64, MEMBER_F32
from core.member_dtypes import MEMBER_U8, MEMBER_I64  # lane thin3-core: THE RAGGED X's item dtypes
from core.member_dtypes import MEMBER_I32  # lane capi-root2: an id list given as int32 (R's integer), widened once
from std.memory import unsafe_memcpy  # lane thin3-core: THE RAGGED X's join
from core.member_lent import lent_len, lent_f64_ptr
from core.member_present import MEMBER_Y_MATRIX  # audit runtime-decisions: a y given as columns is a matrix y
from core.member_labels_types import MEMBER_CLASSES_GIVEN  # audit runtime-decisions: and routed as a whole y is
from core.host_parallel import host_parallelize  # audit runtime-decisions: the columns stacked across the cores
# lane core11 (py-thin R3): a described label set admitted by the one admission
from core.admission_array import (
    admission_array, ADMIT_LAYOUT_STRIDED, ADMIT_LAYOUT_COLUMN_MAJOR, ADMIT_ACCEPT_CORE_REALS,
)

#: audit runtime-decisions: the rows one task of `member_call_columns`' stacking copies (a chunk of the host split)
comptime _COLUMN_CHUNK = 4096


def _truthy(v: SchemaValue) -> Bool:
    """Python's bool(v) of a flag keyword (core/meta_admit_boost.mojo `_truthy`'s rule, which that module keeps
    private)."""
    if v.kind == SCHEMA_VALUE_INT:
        return v.integer != 0
    if v.kind == SCHEMA_VALUE_FLOAT or v.kind == SCHEMA_VALUE_BOOL:
        return v.number != 0.0
    if v.kind == SCHEMA_VALUE_TEXT:
        return v.text.byte_length() > 0
    if v.kind == SCHEMA_VALUE_NONE:
        return False
    if v.kind == SCHEMA_VALUE_ESTIMATOR:
        return True
    if v.kind == SCHEMA_VALUE_ESTIMATOR_LIST:
        return v.integer > 0
    return len(v.numbers) > 0 or len(v.keys) > 0 or v.lent_count > 0


def member_call_flag_choice(e: SchemaEstimator, method: Int, names: List[String], methods: List[Int],
                            exclusive: String, keys: List[String], values: List[SchemaValue]) raises -> Int:
    """THE FLAG DISPATCH (row 26; was the template's `python_flags` lines): `names[k]` a flag keyword of method `method`
    of `e` and `methods[k]` the index (in `e.methods`) of the method it selects, -1 when the schema names a method the
    estimator does not have. More than one flag set (truthy, as Python reads it) is refused in `exclusive` (the
    schema's words, "" none: then the first set flag wins, as Python's `if` chain reads them); one set answers its
    method's index, its outputs in Python's order (the schema's "returns": the adapter lays them out by name); a selected
    method the class does not serve is refused in words (none today: the generator refuses a flag whose method its class
    does not have, and no method has a c_pending). None set: `method`.
    Once per call of a method with flags; one length test otherwise."""
    if len(names) == 0:
        return method
    var chosen = -1
    var set_count = 0
    for k in range(len(names)):  # small-loop(the flags of one method: one or two)
        for j in range(len(keys)):  # small-loop(the call's keywords)
            if keys[j] == names[k] and _truthy(values[j]):
                set_count += 1
                if chosen < 0:
                    chosen = k
    if set_count == 0:
        return method
    if set_count > 1 and exclusive.byte_length() > 0:
        raise Error(exclusive)
    var target = methods[chosen]
    if target < 0 or e.methods[target].c_pending.byte_length() > 0:
        var target_name = e.methods[target].name.copy() if target >= 0 else String("?")
        raise Error("NotImplementedError: " + e.name + "." + e.methods[method].name + "(" + names[chosen] + "=True) is "
            + "the method " + target_name + ", which this package does not offer")
    return target


def member_call_alias(names: List[String], targets: List[String], mut call: MemberCall, keys: List[String],
                      values: List[SchemaValue]) raises:
    """THE INPUT ALIAS (row 26; was the template's `python_input_alias` lines): `names[k]` another name of the input
    `targets[k]` (the schema's "python_input_alias": {"Y": "y"}). An alias given as the named ARRAY keyword of its own
    name is the input when the input itself is not given (`call.y` rows 0); when both are given the input's own value
    wins (the old door's rule). The view is the value's own elements (float64: the door's one input cast reads it, as it
    reads a float64 y), no copy. Only `y` is an alias target (the generator refuses any other: WIRING). Once per call of
    a method with an alias; one length test otherwise."""
    for k in range(len(names)):  # small-loop(the aliases of one method: one)
        if targets[k] != "y":
            raise Error("NotImplementedError: mojolearn core C API: an input alias names y only (" + names[k] + " -> "
                + targets[k] + ")")
        for j in range(len(keys)):  # small-loop(the call's keywords)
            if keys[j] != names[k] or values[j].kind != SCHEMA_VALUE_ARRAY:
                continue
            if call.y.rows > 0:
                break  # the input's own name wins
            var count = lent_len(values[j])
            var cols = values[j].cols
            var rows = count if cols == 0 else count // cols
            call.y = MemberMatrix(Int(lent_f64_ptr(values[j])), rows, 1 if cols == 0 else cols, MEMBER_F64)
            break


def member_call_exog(e: SchemaEstimator, operation: Int, query: Int, fit: Bool, mut call: MemberCall,
                     mut keys: List[String], mut values: List[SchemaValue], mut held: List[Float32]) raises:
    """THE REGRESSORS GIVEN BY NAME (lane runtime-decisions; was python_capi `_exog_rows` / `_series_of` and the
    template's `inputs=(('exog', ...),)`, which no core step read: the keyword was refused as unexpected): a method
    whose schema inputs declare `exog` (SCHEMA_INPUT_EXOG: ARIMA's fit, forecast, predict) takes the named ARRAY
    "exog" as its regressors, X of the C form, in whatever rank the caller holds it: its float32 words (one copy into
    `held`, which the caller keeps alive past the member call) as one column, laid out (series x steps) x n_exog by the
    member, which knows the series and steps (tsa/forecast_member.mojo `forecast_exog_rows`). An "exog" of None is
    dropped; given together with X it is refused. The keyword leaves `keys` / `values` (it is no param). One compare
    per keyword for every other call."""
    var at = -1
    for j in range(len(keys)):  # small-loop(the call's keywords)
        if keys[j] == "exog":
            at = j
            break
    if at < 0:
        return
    var takes = False
    for i in range(len(e.methods)):  # small-loop(the estimator's methods, once per call given "exog")
        ref m = e.methods[i]
        if m.op == operation and (m.fit_output == query if fit else m.query == query) and (
                m.inputs & SCHEMA_INPUT_EXOG) != 0:
            takes = True
            break
    if not takes:
        return  # an "exog" PARAM of another method (MixedLM.predict's): the schema reads it
    var v = values[at].copy()
    _ = keys.pop(at)
    _ = values.pop(at)
    if v.kind == SCHEMA_VALUE_NONE:
        return
    if v.kind != SCHEMA_VALUE_ARRAY:
        raise Error("TypeError: " + e.name + ": exog must be an array of regressors")
    if call.x.rows > 0:
        raise Error("TypeError: " + e.name + ": the regressors are given twice (X and exog)")
    var count = lent_len(v)
    # audit runtime-decisions: the value's own rows x cols (a vector n x 1; a rank-3 or higher array in the X_STEPS
    # form, rows its leading axis, cols the rest: capi `_strided_value`), so the member applies origin/main's
    # `_exog_array` rules by shape (tsa/forecast_member.mojo `forecast_exog_rows`), not by element count alone
    var cols = v.cols if v.cols > 0 else 1
    if count % cols != 0:
        raise Error("ValueError: " + e.name + ": exog holds " + String(count) + " values, not whole rows of "
            + String(cols))
    var src = lent_f64_ptr(v)
    held = List[Float32](capacity=count)
    for k in range(count):  # small-loop(the regressors' elements, once per call: the one float32 cast X takes)
        held.append(Float32(src[unsafe_offset=k]))
    call.x = MemberMatrix(Int(held.unsafe_ptr()), count // cols, cols, MEMBER_F32)
    _ = v.kind  # the value (and its words) alive past the copy


def member_column_index(key: String, input: String) -> Int:
    """k of a keyword "<input>.<k>" (k a decimal of one to four digits), else -1. A few byte compares per keyword."""
    var kb = key.as_bytes()
    var pb = input.as_bytes()
    var p = len(pb)
    if len(kb) < p + 2 or len(kb) > p + 5:
        return -1
    for i in range(p):  # small-loop(the input name's bytes)
        if kb[i] != pb[i]:
            return -1
    if kb[p] != UInt8(46):  # "."
        return -1
    var k = 0
    for i in range(p + 1, len(kb)):  # small-loop(at most four digits)
        if kb[i] < UInt8(48) or kb[i] > UInt8(57):
            return -1
        k = k * 10 + Int(kb[i] - UInt8(48))
    return k


def _stack_columns(addresses: List[Int], rows: Int, mut held: List[Float64]):
    """The float64 columns at `addresses` (each `rows` elements) as ONE row-major rows x k block in `held`, copied
    once, split across the host's cores by chunks of rows (`host_parallelize`)."""
    var k = len(addresses)
    held = List[Float64](length=rows * k, fill=Float64(0.0))
    var dst_address = Int(held.unsafe_ptr())
    var src_address = Int(addresses.unsafe_ptr())
    var units = (rows + _COLUMN_CHUNK - 1) // _COLUMN_CHUNK
    def task(unit: Int) {imm dst_address, imm src_address, imm rows, imm k}:
        var dst = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=dst_address)
        var srcs = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=src_address)
        var stop = min(rows, (unit + 1) * _COLUMN_CHUNK)
        for r in range(unit * _COLUMN_CHUNK, stop):  # native data loop (one chunk of rows of the stacked input)
            for j in range(k):  # small-loop(the input's columns)
                dst[unsafe_offset=r * k + j] = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=srcs[unsafe_offset=j])[unsafe_offset=r]
    host_parallelize(task, units, rows * k)
    _ = len(addresses)  # read by every task above


def _take_columns(estimator: String, input: String, names: List[String], mut keys: List[String],
                  mut values: List[SchemaValue], mut held: List[Float64]) raises -> Int:
    """The keywords "<input>.0" .. "<input>.<k-1>" taken out of `keys` / `values` and stacked into `held` (rows x k
    float64, row-major); answers the rows, -1 when no such keyword was given. A missing column (a gap in 0 .. k-1)
    is refused in origin/main's words ("ID, TIME are given together", the method's `names` when it declares them),
    a column that is not one vector of numbers, or columns of unequal lengths, in words naming them."""
    var found = List[Int]()
    var at = List[Int]()
    for j in range(len(keys)):  # small-loop(the call's keywords)
        var k = member_column_index(keys[j], input)
        if k >= 0:
            found.append(k)
            at.append(j)
    if len(found) == 0:
        return -1
    var count = 0
    for i in range(len(found)):  # small-loop(the columns given)
        count = max(count, found[i] + 1)
    var expected = max(count, len(names))
    if len(found) != expected:
        raise Error("TypeError: " + _column_names(input, names, expected) + " are given together")
    var addresses = List[Int](length=count, fill=-1)
    var rows = -1
    for i in range(len(found)):  # small-loop(the columns given)
        ref v = values[at[i]]
        var k = found[i]
        if addresses[k] != -1:
            raise Error("TypeError: " + input + "." + String(k) + " is given more than once")
        if (v.kind != SCHEMA_VALUE_ARRAY and v.kind != SCHEMA_VALUE_NUMBERS) or v.cols > 1 or (
                v.lent_data != 0 and v.lent_dtype != MEMBER_F64):
            var name = names[k].copy() if k < len(names) else input + "." + String(k)
            raise Error("TypeError: " + estimator + ": " + name + " must be one column of numbers")
        var n = lent_len(v)
        if rows >= 0 and n != rows:
            raise Error("ValueError: " + estimator + ": " + _column_names(input, names, expected)
                        + " differ in length (" + String(rows) + " and "
                + String(n) + ")")
        rows = n
        addresses[k] = Int(lent_f64_ptr(v))
    _stack_columns(addresses, rows, held)
    # the keywords leave the call (they are no params): from the last index down, so the earlier indexes hold
    var i = len(at) - 1
    while i >= 0:  # small-loop(the columns given)
        _ = keys.pop(at[i])
        _ = values.pop(at[i])
        i -= 1
    return rows


def _column_names(input: String, names: List[String], count: Int) -> String:
    """Column names used in admission errors, formatted only on refusal."""
    var words = String("")
    for k in range(count):  # small-loop(the input's column names, on refusal)
        if k > 0:
            words += ", "
        if k < len(names):
            words += names[k]
        else:
            words += input + "." + String(k)
    return words^


def member_call_columns(e: SchemaEstimator, operation: Int, query: Int, fit: Bool, mut call: MemberCall,
                        mut keys: List[String], mut values: List[SchemaValue], mut held_x: List[Float64],
                        mut held_y: List[Float64]) raises:
    """AN INPUT GIVEN AS ITS COLUMNS (audit runtime-decisions; was python_capi `_columns` and `_structured_y`, NumPy's
    column_stack in the adapter, and anndata.py's `obs[keys].to_numpy()`): the keywords "X.0" .. "X.<k-1>" are X's
    columns one by one (NonlinearMixedEffects.fit(ID, TIME, DV): the method's `x_columns` names them, the schema's
    "input_names"), "y.0" .. "y.<k-1>" y's (a structured y's fields, scikit-survival's (event, time); RegressOut's
    covariates by obs key), each a vector the adapter LENDS as it holds it (any dtype: the C decode converts once). The
    core stacks them ONCE into a rows x k float64 block, split across the cores (`_stack_columns`), as origin/main's
    column_stack did (the same values, so the same bits after the fit's cast), and sets call.x / call.y (y a matrix,
    MEMBER_Y_MATRIX). `held_x` / `held_y` keep the words; the caller names them again after the member call. X given
    whole beside its columns is refused. A call with no such keyword pays one prefix test per keyword."""
    var has_columns = False
    for j in range(len(keys)):  # small-loop(the call's keywords)
        if keys[j].startswith("X.") or keys[j].startswith("y."):
            has_columns = True
            break
    if not has_columns:
        return
    var names = List[String]()
    for i in range(len(e.methods)):  # small-loop(the estimator's methods, once per call given columns)
        ref m = e.methods[i]
        if m.op == operation and (m.fit_output == query if fit else m.query == query):
            names = m.x_columns.copy()
            break
    var x_rows = _take_columns(e.name, String("X"), names, keys, values, held_x)
    if x_rows >= 0:
        if call.x.given():
            raise Error("TypeError: " + e.name + ": X is given both whole and as its columns")
        call.x = MemberMatrix(Int(held_x.unsafe_ptr()), x_rows, len(held_x) // max(x_rows, 1), MEMBER_F64)
    var y_rows = _take_columns(e.name, String("y"), List[String](), keys, values, held_y)
    if y_rows >= 0:
        if call.y.given():
            raise Error("TypeError: " + e.name + ": y is given both whole and as its columns")
        # (a fit's y of columns is a matrix y, MEMBER_Y_MATRIX as python_capi `_fit` marked the stacked one; another
        # call's y is the plain float64 view `_call_y` sent)
        call.y = MemberMatrix(Int(held_y.unsafe_ptr()), y_rows, len(held_y) // max(y_rows, 1),
                              (MEMBER_F64 | MEMBER_Y_MATRIX) if fit else MEMBER_F64)
        # y as the caller holds it, routed by the method's schema inputs (a structured y's "y_pairs"), as the adapters'
        # whole y is (capi ABI 14 MOJOLEARN_CLASSES_GIVEN; a fit's: another call reads y as its method declares it)
        if fit:
            call.classes = MEMBER_CLASSES_GIVEN


def member_call_block_keywords(items: List[String], flags: List[String], counts: List[String],
                               block_names: List[String], mut keys: List[String], mut values: List[SchemaValue]) raises:
    """THE BLOCK KEYWORDS' DERIVED PARAMS (row 27; was the template's `python_block_keywords` lines: `flag=(x is not
    None)`, `count=len(x)`): `items[k]` a keyword whose arrays travel as entries of the call's NAMED array block named
    `items[k]` (`block_names`: the block's names, in order), `flags[k]` the param that says it was given ("" none),
    `counts[k]` the param that holds its array count ("" none). Each derived param is appended to the call's named
    values (BOOL / INT), so the method's keyword reader checks and packs it as any keyword; one given by the caller is
    refused (the adapter never passes it: Python's signature has no such argument). Once per call of a method with
    block keywords; one length test otherwise."""
    for k in range(len(items)):  # small-loop(the block keywords of one method: one or two)
        var count = 0
        for b in range(len(block_names)):  # small-loop(the call's named block entries)
            if block_names[b] == items[k]:
                count += 1
        if flags[k].byte_length() > 0:
            _derived(keys, values, flags[k], SchemaValue(SCHEMA_VALUE_BOOL, 1.0 if count > 0 else 0.0, String("")))
        if counts[k].byte_length() > 0:
            _derived(keys, values, counts[k], SchemaValue(SCHEMA_VALUE_INT, 0.0, Int64(count), String("")))


def _derived(mut keys: List[String], mut values: List[SchemaValue], name: String, var value: SchemaValue) raises:
    for j in range(len(keys)):  # small-loop(the call's keywords)
        if keys[j] == name:
            raise Error("TypeError: mojolearn core C API: " + name + " is derived from the call's array block; do not "
                + "give it")
    keys.append(name.copy())
    values.append(value^)


# ---- THE RAGGED X (lane thin3-core, 2026-12-09; adapters-dedup-PLAN.md row 31, owed by thin2-core): a "ragged"
# {"X": "y"} method (BpeTokenizer.encode_batch / train: documents, decode_batch / decode_bytes_batch: id lists) takes
# its items as an ARRAY LIST, the array block's entries named "X" (or a NULL keys list: every entry an item), each
# item one vector of its own length in the method's item dtype (SchemaMethod.ragged_x: U8 bytes or I64 ids), lent by
# pointer as the caller holds it. The core joins them ONCE into X (1 x total) and makes y their lengths (int64, d x 1),
# the form the member has always read, so no adapter loops over the items to flatten them (was python_capi `_ragged`,
# Rust rs:6556, Go admit.go:61-91, Julia `_raggeds`, R glue.c: each joined the items and counted their lengths).
# Offsets are one prefix sum over the item count; the bytes are copied across the host's cores by blocks of items, so
# the joined X is the same for any worker count. A call without such a block pays one compare (`ragged_x == 0`).

comptime _RAGGED_CHUNK = 256  # items per task of the join (a few KB to MB of text each block)


#: lane core10 (item 4): the ids one task of `member_call_ids_x`' cast writes
comptime _IDS_CHUNK = 16384
#: core/admission_array.mojo ADMIT_LAYOUT_COLUMN_MAJOR (restated: this module imports no admission module)
comptime _COLUMN_MAJOR = 256


def member_call_ids_x(estimator: String, mut call: MemberCall, mut held: List[Int64]) raises:
    """INT64 IDS AS X (lane core10, item 4; thin8-g2 FOR core: R / MATLAB / Julia numbers, R's integer): X of a method
    whose X is int64 ids given whole (SchemaMethod.x_ids: a tokenizer's decode) given as float64, float32 or int32 is
    cast ONCE to int64 into `held` (row-major; a column-major X read in row-major order), across the host's cores by
    chunks of ids; a non-whole or non-finite float and INT32_MIN (R's integer NA) refused in words naming the element,
    as `member_call_ragged` refuses an id list's. A row-major int64 X (or no X, or another dtype: the member's own
    refusal) passes untouched; a column-major one is laid out row-major by the same pass (lane w712: was Julia's own
    permuted copy, the member reading the words in the order they lie). The caller names `held` again after the member
    call. Once per such call."""
    if call.x.data == 0:
        return
    var dtype = call.x.dtype
    var source = dtype & 255
    if (dtype & ~(255 | _COLUMN_MAJOR)) != 0 or (source != MEMBER_F64 and source != MEMBER_F32
                                                   and source != MEMBER_I32 and source != MEMBER_I64):
        return
    if source == MEMBER_I64 and ((dtype & _COLUMN_MAJOR) == 0 or call.x.rows <= 1 or call.x.cols <= 1):
        return  # (one row or one column: the same order either way)
    var rows = call.x.rows
    var cols = call.x.cols
    # (lane core-audit2: was `cols = max(call.x.cols, 1)`, so an X of rows x 0 read `rows` elements from a buffer of
    # none; an empty X now casts nothing and answers its rows x 0 shape in int64)
    var n = rows * cols if rows > 0 and cols > 0 else 0
    var steps = call.x.steps  # (kept: the int64 view below is the same X)
    var column_major = (dtype & _COLUMN_MAJOR) != 0 and rows > 1 and call.x.cols > 1
    held = List[Int64](length=max(n, 1), fill=Int64(0))
    var units = max(1, (n + _IDS_CHUNK - 1) // _IDS_CHUNK)
    var bad = List[Int](length=units, fill=-1)  # each task's first refused element (row-major index), -1 none
    var src = call.x.data
    var dst = Int(held.unsafe_ptr())
    var at_bad = Int(bad.unsafe_ptr())

    def task(unit: Int) {imm src, imm dst, imm at_bad, imm n, imm rows, imm cols, imm column_major, imm source}:
        var out = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=dst)
        var refused = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=at_bad)
        for k in range(unit * _IDS_CHUNK, min(n, (unit + 1) * _IDS_CHUNK)):  # native data loop (this task's ids)
            var at = (k % cols) * rows + k // cols if column_major else k
            var ok = True
            if source == MEMBER_I32:
                var w = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=src)[unsafe_offset=at]
                ok = w != Int32.MIN
                out[unsafe_offset=k] = Int64(w)
            elif source == MEMBER_I64:
                out[unsafe_offset=k] = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=src)[unsafe_offset=at]
            else:
                var v: Float64
                if source == MEMBER_F64:
                    v = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=src)[unsafe_offset=at]
                else:
                    v = Float64(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=src)[unsafe_offset=at])
                ok = (v > -9.2e18 and v < 9.2e18) and Float64(Int64(v)) == v  # (NaN fails the range)
                out[unsafe_offset=k] = Int64(v) if ok else Int64(0)
            if not ok and refused[unsafe_offset=unit] < 0:
                refused[unsafe_offset=unit] = k

    host_parallelize(task, units, n * 8)
    _ = src
    for u in range(units):  # small-loop(the cast's chunks: the first refused element, in order)
        if bad[u] >= 0:
            var what = String("NA (a missing integer)") if source == MEMBER_I32 else String("not a whole number")
            raise Error("ValueError: " + estimator + ": X, element " + String(bad[u]) + ", is " + what
                + "; ids are whole numbers")
    _ = len(bad)
    call.x = MemberMatrix(dst, rows, cols, MEMBER_I64)
    call.x.steps = steps


def member_call_ragged_empty(item_dtype: Int, mut call: MemberCall, mut held_x: List[UInt8], mut held_y: List[Int64]):
    """THE EMPTY RAGGED X (lane thin5-core, D4; thin4-core's open doubt): a ragged method called with NO X and no array
    list (the language's empty item list: no entry to send) is the X of ZERO items, as it was before thin3-core (the
    old adapter's join of no items): call.x the 1 x 0 X in the item dtype, call.y the 0 x 1 int64 lengths. The member
    decides whether zero items are acceptable, in its own words. `held_x` / `held_y` back the two views (one word each,
    so the views are given); the caller names them again after the member call. Once per such call."""
    held_x = List[UInt8](length=8, fill=UInt8(0))
    held_y = List[Int64](length=1, fill=Int64(0))
    call.x = MemberMatrix(Int(held_x.unsafe_ptr()), 1, 0, item_dtype)
    call.y = MemberMatrix(Int(held_y.unsafe_ptr()), 0, 1, MEMBER_I64)


#: what the joined items of a U8 ragged X are (lane w1373): `call.x_text_info.cols` of a call that gives no table. TEXT: the
#: caller's first entry has the dtype word MOJOLEARN_DTYPE_TEXT (its bits 0 to 7), which says that every item is a text of the
#: caller's language, as UTF-8; BYTES: byte strings, or texts of a caller that does not say so. 0: no item list
comptime RAGGED_ITEMS_BYTES = 1
comptime RAGGED_ITEMS_TEXT = 2


def member_call_ragged(estimator: String, item_dtype: Int, n: Int, keys: Int, arrays: Int, ranks: Int, shapes: Int,
                       dtypes: Int, mut call: MemberCall, mut held_x: List[UInt8], mut held_y: List[Int64]) raises -> Bool:
    """THE RAGGED X (above): when `item_dtype` is a ragged method's (MEMBER_U8 / MEMBER_I64) and the call gives an
    array block of `n` entries, every entry is one item of X: joined into `held_x` (call.x, 1 x total in the item
    dtype) with `held_y` their lengths (call.y, d x 1 int64). Answers True when it took the block (the caller then
    treats it as no other block), False when the method is not ragged or there is no block. Refused in words: X also
    given whole, a y also given, an entry not named "X", an item of another dtype, of rank above 2 or a matrix of more
    than one row, or described (strided / column-major: lend the items as plain vectors). The caller names `held_x` /
    `held_y` again after the member call (AGENTS.md part 6: they back call.x / call.y)."""
    if item_dtype == 0 or n <= 0:
        return False
    if call.x.given():
        raise Error("TypeError: " + estimator + ": X is given both whole and as its items (an array list)")
    if call.y.given():
        raise Error("TypeError: " + estimator + ": the items' lengths are the core's (from the array list): give no y")
    var item = 1 if item_dtype == MEMBER_U8 else 8
    var key_words = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=keys)
    var data_words = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=arrays)
    var rank_words = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=ranks)
    var shape_words = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=shapes)
    var dtype_words = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=dtypes)
    held_y = List[Int64](length=n, fill=Int64(0))
    var starts = List[Int](length=n + 1, fill=0)
    var sources = List[Int](length=n, fill=0)
    var admitted = List[List[UInt64]]()  # w5-python: described items' converted copies, read by the join below
    # lane capi-root2 (thin7-core FOR, g2 #1 / g2b R5): an id list's items given as float64 (R / MATLAB / Julia numbers)
    # or int32 (R's integer) are cast ONCE to int64 in the join, a non-whole or non-finite float64 and INT32_MIN (R's
    # integer NA) refused in words naming the item and element (was each such adapter's own "i64" conversion). `cast`
    # each item's source dtype (MEMBER_I64: copied as before); one compare per item for an int64 list
    var cast = List[Int](length=n, fill=item_dtype)
    var any_cast = False
    var texts = item_dtype == MEMBER_U8 and dtypes != 0 and (Int(dtype_words[unsafe_offset=0]) & 255) == SCHEMA_DTYPE_TEXT
    for i in range(n):  # native data loop (the items: one check and one prefix-sum step each, no data touched)
        if keys != 0:
            # the entry's name must be "X" (two bytes read, no text built)
            var name = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=key_words[unsafe_offset=i])
            if key_words[unsafe_offset=i] == 0 or name[unsafe_offset=0] != UInt8(88) or name[unsafe_offset=1] != 0:
                raise Error("TypeError: " + estimator + ": the array list of X takes entries named X only (entry "
                    + String(i) + ")")
        var word = Int(dtype_words[unsafe_offset=i]) if dtypes != 0 else -1
        var rank = Int(rank_words[unsafe_offset=i]) if ranks != 0 else 0
        var data = data_words[unsafe_offset=i]
        var shape_at = shape_words[unsafe_offset=i] if shapes != 0 else 0
        if data != 0 and word >= 0 and (word & ADMIT_LAYOUT_STRIDED) != 0:
            # w5-python: a DESCRIBED item (a `mojolearn_strided` descriptor: python_capi lends every array so) admitted
            # by the core's one admission, as `member_call_label_sets` admits a sample: by pointer when dense in the
            # item dtype (an id list's float64 / int32 too, cast in the join below), else converted once (integers to
            # int64); its extents the descriptor's own words; an EMPTY item not admitted (its dtype never read). Was
            # refused "item 0 of X is dtype word 2048". Once per described item
            var d = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=data)
            rank = Int(d[unsafe_offset=2])
            shape_at = data + 6 * 8
            var size = 1
            for a in range(rank if rank >= 0 and rank <= 8 else 0):  # small-loop(one item's axes)
                size *= Int(d[unsafe_offset=6 + a])
            if size == 0 and rank >= 1:
                data = 0
                word = item_dtype
            else:
                var accept = 1 << item_dtype
                if item_dtype == MEMBER_I64:
                    accept |= (1 << MEMBER_F64) | (1 << MEMBER_I32)
                var held = List[UInt64]()
                var adm = admission_array(data, accept, 511, String("X"), True, False, held)
                admitted.append(held^)
                data = adm.address
                rank = adm.rank
                # a 1 x m row taken by pointer in Fortran order is the same m contiguous words: the plain vector
                word = adm.dtype & ~ADMIT_LAYOUT_COLUMN_MAJOR if rank == 2 and Int(d[unsafe_offset=6]) == 1 else adm.dtype
        if (item_dtype == MEMBER_I64 and (word >> 8) == 0
                and ((word & 255) == MEMBER_F64 or (word & 255) == MEMBER_I32)):
            cast[i] = word & 255
            any_cast = True
            word = item_dtype
        if ((word & 255) != item_dtype or (word >> 8) != 0) and not (texts and i == 0 and word == SCHEMA_DTYPE_TEXT):
            raise Error("TypeError: " + estimator + ": item " + String(i) + " of X is dtype word " + String(word)
                + "; each item is one plain vector of " + (String("uint8 bytes") if item_dtype == MEMBER_U8 else String(
                "int64 ids")))
        var length = 0
        if rank >= 1 and shape_at != 0:
            var shape = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=shape_at)
            if rank == 1:
                length = Int(shape[unsafe_offset=0])
            elif rank == 2 and Int(shape[unsafe_offset=0]) == 1:
                length = Int(shape[unsafe_offset=1])
            else:
                raise Error("ValueError: " + estimator + ": item " + String(i) + " of X has rank " + String(rank)
                    + " (one vector per item)")
        elif rank != 0 or data != 0:
            raise Error("ValueError: " + estimator + ": item " + String(i) + " of X has no shape")
        if length < 0 or (length > 0 and data == 0):
            raise Error("ValueError: " + estimator + ": item " + String(i) + " of X has " + String(length)
                + " elements and no data")
        held_y[i] = Int64(length)
        sources[i] = data
        starts[i + 1] = starts[i] + length
    var total = starts[n]
    held_x = List[UInt8](unsafe_uninit_length=max(total * item, 8))
    var dst = Int(held_x.unsafe_ptr())
    var at_starts = Int(starts.unsafe_ptr())
    var at_sources = Int(sources.unsafe_ptr())
    var units = (n + _RAGGED_CHUNK - 1) // _RAGGED_CHUNK
    var at_cast = Int(cast.unsafe_ptr())
    # each task's first refused element of a cast item: (item, element), -1 none (lane capi-root2)
    var bad = List[Int](length=2 * units, fill=-1)
    var at_bad = Int(bad.unsafe_ptr())

    def task(unit: Int) {imm dst, imm at_starts, imm at_sources, imm item, imm n, imm at_cast, imm at_bad}:
        var s = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=at_starts)
        var src = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=at_sources)
        var how = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=at_cast)
        var refused = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=at_bad)
        for i in range(unit * _RAGGED_CHUNK, min(n, (unit + 1) * _RAGGED_CHUNK)):  # native data loop (this block's items)
            var k = s[unsafe_offset=i + 1] - s[unsafe_offset=i]
            if k <= 0:
                continue
            if how[unsafe_offset=i] == MEMBER_F64:
                # a float64 id list: each element whole and finite, written as int64 (lane capi-root2)
                var from_f64 = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=src[unsafe_offset=i])
                var to_i64 = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=dst + s[unsafe_offset=i] * item)
                for e in range(k):  # native data loop (one item's ids, cast once)
                    var v = from_f64[unsafe_offset=e]
                    if not (v > -9.2e18 and v < 9.2e18) or Float64(Int64(v)) != v:  # (NaN fails the range)
                        if refused[unsafe_offset=2 * unit] < 0:
                            refused[unsafe_offset=2 * unit] = i
                            refused[unsafe_offset=2 * unit + 1] = e
                        to_i64[unsafe_offset=e] = 0
                    else:
                        to_i64[unsafe_offset=e] = Int64(v)
            elif how[unsafe_offset=i] == MEMBER_I32:
                # an int32 id list (R's integer): widened, INT32_MIN (R's NA) refused (lane capi-root2)
                var from_i32 = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=src[unsafe_offset=i])
                var to_i64 = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=dst + s[unsafe_offset=i] * item)
                for e in range(k):  # native data loop (one item's ids, widened once)
                    var w = from_i32[unsafe_offset=e]
                    if w == Int32.MIN:
                        if refused[unsafe_offset=2 * unit] < 0:
                            refused[unsafe_offset=2 * unit] = i
                            refused[unsafe_offset=2 * unit + 1] = e
                    to_i64[unsafe_offset=e] = Int64(w)
            else:
                unsafe_memcpy(dest=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=dst + s[unsafe_offset=i] * item),
                              src=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=src[unsafe_offset=i]), count=k * item)

    host_parallelize(task, units, total * item)
    _ = len(starts)  # read through their addresses by every task above
    _ = len(sources)
    _ = len(cast)
    _ = len(admitted)  # w5-python: the described items' copies, read by the join's tasks
    if any_cast:
        for u in range(units):  # small-loop(the join's blocks: the first refused element, in item order)
            if bad[2 * u] >= 0:
                var i = bad[2 * u]
                var e = bad[2 * u + 1]
                var what = String("not a whole number")
                if cast[i] == MEMBER_I32:
                    what = String("NA (a missing integer)")
                raise Error("ValueError: " + estimator + ": item " + String(i) + " of X, element " + String(e)
                    + ", is " + what + "; ids are whole numbers")
    _ = len(bad)
    call.x = MemberMatrix(dst, 1, total, item_dtype)
    call.y = MemberMatrix(Int(held_y.unsafe_ptr()), n, 1, MEMBER_I64)
    call.x_text_info.cols = RAGGED_ITEMS_TEXT if texts else RAGGED_ITEMS_BYTES  # (no row: no reader of a table sees it)
    return True


# ---- THE LABEL SETS (lane core8, 2026-12-09; capi-root2 NOT DONE: MultiLabelBinarizer.fit / transform / fit_transform):
# a method whose y is an iterable of label collections, one per sample (schema "python_ragged" {"y": {"counts": "X",
# "values": "y"}}; the generator marks it SchemaMethod.ragged_x = RAGGED_LABEL_SETS), takes them as an ARRAY LIST:
# the array block's entries named "y" (or a NULL keys list), one per sample, each a vector of that sample's labels
# (float32 / float64 / int32 / int64 numbers, or TEXT: NUL-ended UTF-8 values back to back, its extent the label count;
# every non-empty entry of one dtype). The core joins them ONCE into y (every label, sample after sample, m x 1 in that
# dtype) and makes X each sample's label count (n x 1 float32), the C form the member reads (x_prep/prep_member.mojo
# `_mlb_program`); was every adapter's flatten-and-count loop. The copy runs across the host's cores by blocks of
# samples (a TEXT entry's byte length is found in the same parallel pass), so the join is the same for any worker count.

#: SchemaMethod.ragged_x's word for a label-sets method (never a MEMBER_* dtype code; the ragged-X words are 3 and 4)
comptime RAGGED_LABEL_SETS = 1 << 20


def _label_item_bytes(dtype: Int) -> Int:
    """Bytes of one label of `dtype` (0 for TEXT: variable, -1 for a dtype the label sets do not take)."""
    if dtype == MEMBER_F32 or dtype == MEMBER_I32:
        return 4
    if dtype == MEMBER_F64 or dtype == MEMBER_I64:
        return 8
    if dtype == SCHEMA_DTYPE_TEXT:
        return 0
    return -1


def member_call_label_sets(estimator: String, n: Int, keys: Int, arrays: Int, ranks: Int, shapes: Int, dtypes: Int,
                           mut call: MemberCall, mut held_x: List[Float32], mut held_y: List[UInt8]) raises -> Bool:
    """THE LABEL SETS (above): the `n` entries of the array block, one sample's labels each, joined into `held_y`
    (call.y, m x 1 in the labels' dtype) with `held_x` each sample's label count (call.x, n x 1 float32). True when it
    took the block. Refused in words: X or y also given, an entry not named "y", a label dtype other than float32 /
    float64 / int32 / int64 / TEXT, entries of two dtypes, an entry of rank above 2 or a matrix of more than one row.
    A DESCRIBED entry (MOJOLEARN_LAYOUT_STRIDED: lane core11, py-thin R3) is admitted first by the one admission (any
    numeric type or layout; an empty one's dtype never read, R6); an undescribed column-major word is still refused
    (lend it plain or described). The caller names `held_x` /
    `held_y` again after the member call (AGENTS.md part 6: they back call.x / call.y). Once per such call."""
    if n <= 0:
        return False
    if call.x.given() or call.y.given():
        raise Error("TypeError: " + estimator + ": y is given as its samples' label sets (an array list): give no X "
            + "and no y beside it")
    var key_words = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=keys)
    var data_words = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=arrays)
    var rank_words = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=ranks)
    var shape_words = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=shapes)
    var dtype_words = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=dtypes)
    held_x = List[Float32](length=n, fill=Float32(0))
    var counts = List[Int](length=n, fill=0)
    var sources = List[Int](length=n, fill=0)
    var dtype = -1
    var labels = 0
    var admitted = List[List[UInt64]]()  # lane core11 (R3): described entries' converted copies, read by the join below
    for i in range(n):  # native data loop (the samples: one check each, no label touched)
        if keys != 0:
            # the entry's name must be "y" (two bytes read, no text built)
            var name = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=key_words[unsafe_offset=i])
            if key_words[unsafe_offset=i] == 0 or name[unsafe_offset=0] != UInt8(121) or name[unsafe_offset=1] != 0:
                raise Error("TypeError: " + estimator + ": the array list of y takes entries named y only (entry "
                    + String(i) + ")")
        var word = Int(dtype_words[unsafe_offset=i]) if dtypes != 0 else -1
        var rank = Int(rank_words[unsafe_offset=i]) if ranks != 0 else 0
        var data = data_words[unsafe_offset=i]
        var shape_at = shape_words[unsafe_offset=i] if shapes != 0 else 0
        if data != 0 and word >= 0 and (word & ADMIT_LAYOUT_STRIDED) != 0:
            # lane core11 (py-thin R3): a DESCRIBED sample (a `mojolearn_strided` descriptor) admitted by the core's
            # one admission: numbers by pointer when dense in float32 / float64 / int32 / int64, any other numeric
            # type or layout converted once (integers to int64); its extents are the descriptor's own words. An EMPTY
            # sample is not admitted at all (R6: its dtype is never read, whatever it is). Once per described sample
            var d = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=data)
            rank = Int(d[unsafe_offset=2])
            shape_at = data + 6 * 8
            var size = 1
            for a in range(rank if rank >= 0 and rank <= 8 else 0):  # small-loop(one sample's axes)
                size *= Int(d[unsafe_offset=6 + a])
            if size == 0 and rank >= 1:
                data = 0  # no label: neither its dtype nor its layout is read
                word = -1
            else:
                var held = List[UInt64]()
                var adm = admission_array(data, ADMIT_ACCEPT_CORE_REALS, 511, String("y"), True, False, held)
                admitted.append(held^)
                data = adm.address
                rank = adm.rank
                # a 1 x m row taken by pointer in Fortran order is the same m contiguous words: the plain vector
                word = adm.dtype & ~ADMIT_LAYOUT_COLUMN_MAJOR if rank == 2 and Int(d[unsafe_offset=6]) == 1 else adm.dtype
        var length = 0
        if rank >= 1 and shape_at != 0:
            var shape = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=shape_at)
            if rank == 1:
                length = Int(shape[unsafe_offset=0])
            elif rank == 2 and Int(shape[unsafe_offset=0]) == 1:
                length = Int(shape[unsafe_offset=1])
            else:
                raise Error("ValueError: " + estimator + ": sample " + String(i) + "'s labels have rank "
                    + String(rank) + " (one vector of labels per sample)")
        elif rank != 0 or data != 0:
            raise Error("ValueError: " + estimator + ": sample " + String(i) + "'s labels have no shape")
        if length < 0 or (length > 0 and data == 0):
            raise Error("ValueError: " + estimator + ": sample " + String(i) + "'s labels are " + String(length)
                + " values with no data")
        if length > 0:
            if (word >> 8) != 0 or _label_item_bytes(word & 255) < 0:
                raise Error("TypeError: " + estimator + ": sample " + String(i) + "'s labels are dtype word "
                    + String(word) + "; labels are one plain vector of numbers (float32, float64, int32, int64) or "
                    + "of texts")
            if dtype < 0:
                dtype = word & 255
            elif (word & 255) != dtype:
                raise Error("TypeError: " + estimator + ": sample " + String(i) + "'s labels are of another dtype than "
                    + "the earlier samples' (dtype word " + String(word & 255) + ", not " + String(dtype) + ")")
        counts[i] = length
        sources[i] = data
        held_x[i] = Float32(length)
        labels += length
    if dtype < 0:
        dtype = MEMBER_F64  # every sample has no label: an empty y of numbers
    var item = _label_item_bytes(dtype)
    var units = (n + _RAGGED_CHUNK - 1) // _RAGGED_CHUNK
    var at_counts = Int(counts.unsafe_ptr())
    var at_sources = Int(sources.unsafe_ptr())
    # each sample's byte length (a TEXT sample's found by walking its NULs, in the parallel pass below)
    var sizes = List[Int](length=n, fill=0)
    var at_sizes = Int(sizes.unsafe_ptr())

    def measure(unit: Int) {imm at_counts, imm at_sources, imm at_sizes, imm item, imm n}:
        var c = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=at_counts)
        var src = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=at_sources)
        var size = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=at_sizes)
        for i in range(unit * _RAGGED_CHUNK, min(n, (unit + 1) * _RAGGED_CHUNK)):  # native data loop (this block)
            if item > 0 or c[unsafe_offset=i] == 0:
                size[unsafe_offset=i] = c[unsafe_offset=i] * item
                continue
            var bytes = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=src[unsafe_offset=i])
            var at = 0
            for _ in range(c[unsafe_offset=i]):  # native data loop (one sample's texts: each to its NUL)
                while bytes[unsafe_offset=at] != 0:
                    at += 1
                at += 1
            size[unsafe_offset=i] = at

    host_parallelize(measure, units, labels * 8)
    var starts = List[Int](length=n + 1, fill=0)
    for i in range(n):  # native data loop (one prefix-sum step per sample)
        starts[i + 1] = starts[i] + sizes[i]
    var total = starts[n]
    held_y = List[UInt8](unsafe_uninit_length=max(total, 8))
    var dst = Int(held_y.unsafe_ptr())
    var at_starts = Int(starts.unsafe_ptr())

    def join_task(unit: Int) {imm dst, imm at_starts, imm at_sources, imm n}:
        var s = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=at_starts)
        var src = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=at_sources)
        for i in range(unit * _RAGGED_CHUNK, min(n, (unit + 1) * _RAGGED_CHUNK)):  # native data loop (this block)
            var k = s[unsafe_offset=i + 1] - s[unsafe_offset=i]
            if k > 0:
                unsafe_memcpy(dest=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=dst + s[unsafe_offset=i]),
                              src=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=src[unsafe_offset=i]), count=k)

    host_parallelize(join_task, units, total)
    _ = len(admitted)  # lane core11: described samples' copies, read by the join above (AGENTS.md part 6)
    _ = len(counts)  # read through their addresses by the tasks above
    _ = len(sources)
    _ = len(sizes)
    _ = len(starts)
    call.x = MemberMatrix(Int(held_x.unsafe_ptr()), n, 1, MEMBER_F32)
    call.y = MemberMatrix(dst, labels, 1, dtype)
    return True
