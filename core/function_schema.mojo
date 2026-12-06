# SPDX-License-Identifier: Apache-2.0
"""THE FUNCTION SCHEMA READER (lane R1 READER-3, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md 4.2-4.5, ABI 9).
Python-free.

A public FUNCTION (metrics.r2_score, signal.welch, ...) is described by data, as an estimator is:
core/schema/functions/<group>.json, which tools/ops/gen_function_schema.py (lane R2) WRITES into
core/function_schema_table.mojo (`FUNCTION_SCHEMA_COUNT`, `function_schema(index) -> FunctionSchema`,
`function_schema_name(index)`; generated, never edited) with the types below. This file is the reader:

  FunctionSchema          one function: its public path, entry (table, operation, host / device function, layout),
                          its named values as the estimator grammar's params (`params`, a keyword view whose
                          `function` is empty, so an unknown keyword is refused in Python's words for a function:
                          "TypeError: r2_score() got an unexpected keyword argument 'x'"), its arrays and outputs
  function_check(f, keys, values, stage, at)
                          the named values' checks of one stage (FUNCTION_STAGE_CALL: before any array is read,
                          then _SHAPES after the arrays' shapes, then _CONTENTS after their contents), with the Python
                          function's texts, through the estimator reader (core/member_schema.mojo)
  function_pack(f, keys, values)
                          the entry's request: int slots, float slots (`{"int": k}`, `{"float": k}`) or the words of a
                          words-layout entry (`{"word": k}`), sized to the entry's counts
  function_arrays_admit(f, names, rows, cols, dtypes)
                          the call's arrays: each a known name, given once, of a dtype it takes, every required one
                          given, their shapes bound to the rule's names ("[n]", "[n,d]", "[n] or [n,k]"): the
                          dimensions every output's shape is computed from (`FunctionBound`)
  function_output_shape(f, k, bound)
                          [rows, cols] of output k: a scalar [1, 1], an array by its shape rule over the bound names
                          (a name the call body binds itself, such as the class count k: `FunctionBound.put`), a
                          data-sized output [-1, -1] (kept in a RESULT by the call body, lane F0)

The generic C call (core/function_call.mojo, lane F0) reads a FunctionSchema once per call by its index (no name
lookup per call: `mojolearn_function_find` resolves the name once), then these functions in that order, then routes
to the entry (one `entry_ref_call`). Cost: the reader's pass over the given values and arrays, once per call (as the
Python door's UNPACK); nothing per element. Serial by nature.
"""
from core.member_abi import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64
from core.member_schema import schema_check_at, schema_names_check, schema_words_on, SchemaAt, SchemaPacked
from core.member_schema_types import (
    SchemaValue, SchemaEstimator, SCHEMA_STAGE_CONSTRUCT, SCHEMA_STAGE_FIT_X, SCHEMA_STAGE_FIT_DATA,
)

#: How the entry takes its request (FunctionSchema.layout; the JSON's entry "layout").
comptime FUNCTION_LAYOUT_DESCRIPTOR = 0    # a family descriptor: int, float and address slots (core/metrics_reg_entry.mojo)
comptime FUNCTION_LAYOUT_WORDS = 1         # a words request (operation 0 RUN: the words' address and count)

#: An output's kind (FunctionOutput.kind; the JSON's "kind").
comptime FUNCTION_OUTPUT_SCALAR = 0        # one float64 into the call's `values`
comptime FUNCTION_OUTPUT_ARRAY = 1         # an array whose shape follows from the inputs (the caller's dst)
comptime FUNCTION_OUTPUT_DATA = 2          # an array whose size depends on the data (a RESULT the core keeps)

#: The dtypes an array takes (FunctionArray.dtypes, a mask; the JSON's "dtypes").
comptime FUNCTION_DTYPE_F32 = 1
comptime FUNCTION_DTYPE_F64 = 2
comptime FUNCTION_DTYPE_I32 = 4
comptime FUNCTION_DTYPE_I64 = 8
comptime FUNCTION_DTYPE_LABELS = 16        # class labels: any numeric dtype, encoded by the core

#: The stages of a function's named values (C_LIBRARY_PASS3_SPEC.md 4.2 "construct = before any array is read, then
#: after the arrays' shapes, then after their contents"): the estimator grammar's stage words, read this way.
comptime FUNCTION_STAGE_CALL = SCHEMA_STAGE_CONSTRUCT
comptime FUNCTION_STAGE_SHAPES = SCHEMA_STAGE_FIT_X
comptime FUNCTION_STAGE_CONTENTS = SCHEMA_STAGE_FIT_DATA

comptime _LAYOUT_COLUMN_MAJOR = 256  # core/member_host_door.mojo MEMBER_LAYOUT_COLUMN_MAJOR (an adapter's layout bit)


struct FunctionArray(Copyable, Movable):
    """One array a function takes: its keyword `name`, its `role` (x, y_true, y_pred, labels, weights, data, ...),
    the dtypes it takes (FUNCTION_DTYPE_* mask), its `shape` rule ("[n]", "[n,d]", "[n] or [n,k]"; a dimension is a
    name bound across the call's arrays or a whole number), whether it may be omitted, the MEMBER_* dtype the core
    casts it to (`cast`, -1: as given) and the descriptor's address slot it lands in (`address`, -1: none)."""
    var name: String
    var role: String
    var dtypes: Int
    var shape: String
    var optional: Bool
    var cast: Int
    var address: Int

    def __init__(out self, var name: String, dtypes: Int, var shape: String, optional: Bool):
        self.name = name^
        self.role = String("")
        self.dtypes = dtypes
        self.shape = shape^
        self.optional = optional
        self.cast = -1
        self.address = -1


struct FunctionOutput(Copyable, Movable):
    """One output: its `name`, kind (FUNCTION_OUTPUT_*), MEMBER_* dtype and `shape` rule over the bound names
    ("[n]", "[k,k]"; "" for a scalar or a data-sized output)."""
    var name: String
    var kind: Int
    var dtype: Int
    var shape: String

    def __init__(out self, var name: String, kind: Int, dtype: Int, var shape: String):
        self.name = name^
        self.kind = kind
        self.dtype = dtype
        self.shape = shape^


struct FunctionSchema(Movable):
    """One public function (module note). `params` is the keyword view the estimator reader reads: its `name` the
    Python function's own name, its `function` EMPTY (Python's TypeError then names the function alone), its params
    and conds the JSON's, its `words` the words-layout entry's word count. `ints` / `floats` / `addresses` the
    descriptor's slot counts (the entry file's `<FAMILY>_INTS` / `_FLOATS` / `_ADDRESSES`)."""
    var name: String           # the public path: "metrics.r2_score" (`mojolearn_function_name`)
    var module: String         # the public module ("" for the top level)
    var python: String         # the Python source path (FREE)
    var signature: String      # the Python signature text (FREE)
    var devices: Int           # bits 1 << DEVICE_* (the columns it has kernels for)
    var modes: Int             # bits 1 << mode (1 identical, 0 fast)
    var entry_table: String    # the entry's ABI name ("mojolearn.metrics.regression.v1")
    var entry_operation: Int   # the entry's operation code
    var entry_host: String     # "<file>.mojo <function>" of the host (CPU column) entry
    var entry_device: String   # "<file>.mojo <function>" of the device entry ("" none)
    var layout: Int            # FUNCTION_LAYOUT_*
    var params: SchemaEstimator
    var arrays: List[FunctionArray]
    var outputs: List[FunctionOutput]
    var takes_estimator: Bool  # an ESTIMATOR value among its params (C_LIBRARY_PASS3_SPEC.md 3.6)
    var ints: Int
    var floats: Int
    var addresses: Int
    var fixture: String        # its oracle fixture (checks/oracle_fixtures/<family>/<name>.oracle; "" none)

    def __init__(out self, var name: String, var module: String, var function: String):
        """`name` the public path, `module` its module, `function` the Python function's own name."""
        self.name = name^
        self.module = module^
        self.python = String("")
        self.signature = String("")
        self.devices = 0
        self.modes = 0
        self.entry_table = String("")
        self.entry_operation = 0
        self.entry_host = String("")
        self.entry_device = String("")
        self.layout = FUNCTION_LAYOUT_DESCRIPTOR
        self.params = SchemaEstimator(function^, -1, -1, 0)
        self.params.function = String("")  # Python's TypeError names the function itself
        self.arrays = List[FunctionArray]()
        self.outputs = List[FunctionOutput]()
        self.takes_estimator = False
        self.ints = 0
        self.floats = 0
        self.addresses = 0
        self.fixture = String("")

    def short_name(self) -> String:
        """The Python function's own name (the refusals')."""
        return self.params.name.copy()


struct FunctionBound(Copyable, Movable):
    """The dimension names a call's arrays bound (`function_arrays_admit`) and any the call body adds (`put`: the class
    count k of a confusion matrix), with their values."""
    var names: List[String]
    var values: List[Int]

    def __init__(out self):
        self.names = List[String]()
        self.values = List[Int]()

    def get(self, name: String) -> Int:
        """The value bound to `name` (a whole number: itself), -1 when none is."""
        for k in range(len(self.names)):  # small-loop(the bound names of one call: a handful)
            if self.names[k] == name:
                return self.values[k]
        return _literal(name)

    def put(mut self, name: String, value: Int):
        for k in range(len(self.names)):  # small-loop(the bound names of one call)
            if self.names[k] == name:
                self.values[k] = value
                return
        self.names.append(name.copy())
        self.values.append(value)


def _literal(name: String) -> Int:
    """A dimension written as a whole number ("2" in "[n,2]"), else -1."""
    var bytes = name.as_bytes()
    if len(bytes) == 0:
        return -1
    var value = 0
    for b in range(len(bytes)):  # small-loop(the digits of one dimension)
        var c = Int(bytes[b])
        if c < 48 or c > 57:
            return -1
        value = value * 10 + (c - 48)
    return value


def _alternatives(rule: String) -> List[String]:
    """The alternatives of a shape rule ("[n] or [n,k]" -> "[n]", "[n,k]")."""
    var parts = List[String]()
    for piece in rule.split(" or "):  # small-loop(the alternatives of one rule: one or two)
        var trimmed = String(String(piece).strip())
        if trimmed.byte_length() > 0:
            parts.append(trimmed^)
    return parts^


def _dims(alternative: String) -> List[String]:
    """The dimension names of one alternative ("[n,d]" -> "n", "d"; "[]" or "" -> none: a scalar)."""
    var inner = String(alternative.strip())
    if inner.startswith("["):
        var rest = String(inner[byte=1:])  # a temporary first (AGENTS.md part 6: never a slice into its source)
        inner = rest^
    if inner.endswith("]"):
        var head = String(inner[byte=0:inner.byte_length() - 1])
        inner = head^
    var dims = List[String]()
    for piece in inner.split(","):  # small-loop(the dimensions of one alternative: one to three)
        var trimmed = String(String(piece).strip())
        if trimmed.byte_length() > 0:
            dims.append(trimmed^)
    return dims^


def function_check(f: FunctionSchema, keys: List[String], values: List[SchemaValue], stage: Int, at: SchemaAt) raises:
    """The named values' checks of `stage` (FUNCTION_STAGE_*), in the order of the function's JSON (its Python
    door's), with its texts: at FUNCTION_STAGE_CALL first an unknown or repeated keyword (Python's call words) and a
    missing required one. `at` what the stage knows of the data (X's rows: the `n` the arrays bound, for a rows
    bound). Once per stage per call."""
    if stage == FUNCTION_STAGE_CALL:
        schema_names_check(f.params, keys, values)
    schema_check_at(f.params, keys, values, stage, True, at)


def function_pack(f: FunctionSchema, keys: List[String], values: List[SchemaValue]) raises -> SchemaPacked:
    """The entry's request from the checked named values (given, else the defaults): `ints` / `floats` (a descriptor
    entry; sized to the entry's slot counts, zero where no param writes) or `words` (a words-layout entry). A
    value its checks would refuse is never handed here (the call body checks every stage first). Once per call."""
    var packed = schema_words_on(f.params, keys, values)
    while len(packed.ints) < f.ints:  # small-loop(the descriptor's int slots, once per call)
        packed.ints.append(Int64(0))
    while len(packed.floats) < f.floats:  # small-loop(the descriptor's float slots, once per call)
        packed.floats.append(0.0)
    return packed^


def _dtype_bit(dtype: Int) -> Int:
    """The FUNCTION_DTYPE_* bit of a MEMBER_* dtype word (the layout bit cleared), 0 for another dtype."""
    var d = dtype & (_LAYOUT_COLUMN_MAJOR - 1)
    if d == MEMBER_F32:
        return FUNCTION_DTYPE_F32
    if d == MEMBER_F64:
        return FUNCTION_DTYPE_F64
    if d == MEMBER_I32:
        return FUNCTION_DTYPE_I32
    if d == MEMBER_I64:
        return FUNCTION_DTYPE_I64
    return 0


def _bind(f: FunctionSchema, a: FunctionArray, rows: Int, cols: Int, mut bound: FunctionBound) raises:
    """Bind array `a`'s shape (rows x cols as the caller gave it; a vector is rows x 1) to the first alternative of
    its rule whose rank and literal dimensions it matches; a name bound already must agree (the samples' count `n`
    in scikit-learn's check_consistent_length words, any other in ours)."""
    var alternatives = _alternatives(a.shape)
    if len(alternatives) == 0:
        return  # no rule: any shape (the entry checks it)
    var chosen = -1
    for i in range(len(alternatives)):  # small-loop(the alternatives of one rule)
        var dims = _dims(alternatives[i])
        var rank_ok = (len(dims) == 1 and (cols == 1 or cols == 0)) or (len(dims) == 2)
        if not rank_ok:
            continue
        var given: List[Int] = [rows, cols]
        var fits = True
        for d in range(len(dims)):  # small-loop(the dimensions of one alternative)
            var literal = _literal(dims[d])
            if literal >= 0 and literal != given[d]:
                fits = False
        if fits:
            chosen = i
            break
    if chosen < 0:
        raise Error("ValueError: " + f.short_name() + ": " + a.name + " has shape (" + String(rows) + ", " + String(cols)
            + "), not " + a.shape)
    var dims = _dims(alternatives[chosen])
    var given: List[Int] = [rows, cols]
    for d in range(len(dims)):  # small-loop(the dimensions of the chosen alternative)
        if _literal(dims[d]) >= 0:
            continue
        var held = -1
        for k in range(len(bound.names)):  # small-loop(the bound names of one call)
            if bound.names[k] == dims[d]:
                held = bound.values[k]
        if held >= 0 and held != given[d]:
            if dims[d] == "n":
                raise Error("ValueError: Found input variables with inconsistent numbers of samples: [" + String(held)
                    + ", " + String(given[d]) + "]")
            raise Error("ValueError: " + f.short_name() + ": " + a.name + " has " + dims[d] + " = " + String(given[d])
                + ", the other arrays " + String(held))
        if held < 0:
            bound.put(dims[d], given[d])


def function_arrays_admit(f: FunctionSchema, names: List[String], rows: List[Int], cols: List[Int],
                          dtypes: List[Int]) raises -> FunctionBound:
    """The call's arrays (C_LIBRARY_PASS3_SPEC.md 4.2 `array_keys`, `rows`, `cols`, `dtypes`), in the order the
    function lists them (its Python door's): an unknown or repeated name (Python's call words), a missing required
    array (Python's words), a dtype the array does not take, then the shapes bound across the arrays. Returns the
    bound dimensions (`function_output_shape`). Their contents are the entry's or the stage checks' (a cast to
    float32, finiteness: core/admitted_input.mojo). Once per call."""
    var at = List[Int](length=len(f.arrays), fill=-1)
    for k in range(len(names)):  # small-loop(the call's arrays: a handful)
        var found = -1
        for j in range(len(f.arrays)):  # small-loop(the function's arrays)
            if f.arrays[j].name == names[k]:
                found = j
                break
        if found < 0:
            raise Error("TypeError: " + f.short_name() + "() got an unexpected keyword argument '" + names[k] + "'")
        if at[found] >= 0:
            raise Error("TypeError: " + f.short_name() + "() got multiple values for argument '" + names[k] + "'")
        at[found] = k
    var bound = FunctionBound()
    for j in range(len(f.arrays)):  # small-loop(the function's arrays, in its order)
        ref a = f.arrays[j]
        var k = at[j]
        if k < 0:
            if not a.optional:
                raise Error("TypeError: " + f.short_name() + "() missing 1 required positional argument: '" + a.name
                    + "'")
            continue
        var bit = _dtype_bit(dtypes[k])
        var takes = (a.dtypes & bit) != 0 or ((a.dtypes & FUNCTION_DTYPE_LABELS) != 0 and bit != 0)
        if not takes:
            raise Error("TypeError: mojolearn core: " + f.short_name() + ": " + a.name + " of dtype "
                + String(dtypes[k] & (_LAYOUT_COLUMN_MAJOR - 1)) + " is not one it takes")
        _bind(f, a, rows[k], cols[k], bound)
    return bound^


def function_output_shape(f: FunctionSchema, k: Int, bound: FunctionBound) raises -> List[Int]:
    """[rows, cols] of output `k`: [1, 1] a scalar, [-1, -1] a data-sized output (its RESULT), else its shape rule's
    first alternative whose names are all bound (a rank-1 output is rows x 1). Refused in words when none is (a name
    the call body has not bound)."""
    if k < 0 or k >= len(f.outputs):
        raise Error("ValueError: mojolearn core: " + f.name + " has no output " + String(k))
    ref o = f.outputs[k]
    if o.kind == FUNCTION_OUTPUT_SCALAR:
        var one: List[Int] = [1, 1]
        return one^
    if o.kind == FUNCTION_OUTPUT_DATA:
        var data: List[Int] = [-1, -1]
        return data^
    var alternatives = _alternatives(o.shape)
    for i in range(len(alternatives)):  # small-loop(the alternatives of one output rule)
        var dims = _dims(alternatives[i])
        var shape: List[Int] = [1, 1]
        var known = len(dims) >= 1 and len(dims) <= 2
        for d in range(len(dims)):  # small-loop(the dimensions of one alternative)
            if d >= 2:
                break
            var v = bound.get(dims[d])
            if v < 0:
                known = False
            shape[d] = v
        if known:
            return shape^
    raise Error("RuntimeError: mojolearn core: " + f.name + "'s output " + o.name + " has the shape " + o.shape
        + ", which the call's arrays do not size")
