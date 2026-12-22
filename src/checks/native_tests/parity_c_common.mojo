# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The shared steps of the parity_c_* native checks (lane checks-c, 2026-12-09): the neural, sequential, session and
generation behaviours of old Python tests with no successor (parity-audit-E chunks 5 to 8, verdict MISSING; the
REMAINDER item 3 of checks-b-RESULT.md), driven through the core the way the C library drives a state made by name.
No `main()` and no `test_*` here: a helper module, never a check file of its own.

It builds on checks/native_tests/parity_b_common.mojo (lane checks-b: `Kw`, make / free by name, attribute and
parameter reads, `Failures`), which it imports and never edits, and adds what the neural members need:

  THE LAYER-CALL ARGUMENT FORMS (written once, here). A Sequential (core/schema/nn_sequential.json, the member
  sequence/sequential_member.mojo) is built by its layer METHODS called by name, each an X-less TRANSFORM whose query
  rides in `call.block` with MEMBER_FAMILY_QUERY (core/member_host_door.mojo `member_host_call_result`, the C entry's
  core body); the keywords are the method's schema params by NAME, defaults filled by the schema reader, admitted by
  autograd/sequential_admit.mojo `sequential_layer_hook` -> `seq_layer_words` (the old door's words). So
      Sequential(input_shape=(3, 4)).linear(4).leaky_relu(0.2)
  is here
      var m = seq_new(ints2(3, 4)); add_ok(m, "linear", kw_int("out_features", 4)); add_ok(m, "leaky_relu",
      kw_float("negative_slope", 0.2))
  and `add_refusal` answers the method's refusal words ("" when it was added).
  `Sequential.layers` is the core's one RESULT (autograd/sequential_layers_result.mojo): field "<i>.0" the layer's
  name; a code below 9 (linear .. residual) "<i>.1" arg0, "<i>.2" arg1, "<i>.3" its float; every other layer "<i>.1"
  its six integer arguments and "<i>.2" its float. `layers_of` reads it into a `Layers`.

  ADMIT METHODS AND ARRAY BLOCKS (contract C54 / C59). A method with an array block (train_step's X / y, forward's X,
  fit's lengths / target_lengths / validation_data, Session.tensor's data) takes its arrays in the DECLARED order as
  the C caller lays them out (capi/mojolearn_core_capi.mojo `_block_into`): pointers, int64 ranks, pointers to int64
  row-major shapes, int64 dtype words; an absent optional array is a null pointer. `Block` holds them (and the bytes)
  alive for the call; `pc_call` / `pc_fit` hand them over.

  Rank-3 inputs (n, steps, features) ride as MemberMatrix.steps (core/member_abi.mojo "SEQUENCES"); higher ranks are
  the model's input_shape over a flat (n, prod) X (the member's `seq_sample_shape`).

Every helper names its input lists again after the call that read them through an address (AGENTS.md part 6: Mojo
frees a local at its last named use). One step per call; serial by nature (a state is used from one thread).
"""
from std.ffi import external_call
from std.os import getenv, remove
from checks.native_tests.testsuite_cases import require
from checks.native_tests.parity_b_common import Kw, pb_new, pb_free, pb_attr, f64s, texts_of, count_of, has_words
from core.member_abi import (
    MemberCall, MemberMatrix, MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_FAMILY_QUERY, MEMBER_OP_FIT,
)
from core.member_schema_cache import schema_estimator_ref
from core.member_schema_run import schema_method_find
from core.member_schema_types import (
    SchemaValue, SCHEMA_VALUE_NUMBERS, SCHEMA_VALUE_ESTIMATOR, SCHEMA_VALUE_ESTIMATOR_LIST, SCHEMA_VALUE_INT,
    SCHEMA_VALUE_TEXT,
)
from core.member_state_ops import member_state_fit, member_state_outputs, member_state_nested_of
from core.member_schema_types import SchemaNested, SchemaMethod, SCHEMA_OUT_SCALAR
from core.member_state_table import member_state_find
from core.member_host_door import member_host_call_result, member_host_call
from core.result_store import ResultArray
from core.member_digest import member_digest_hex
from core.member_used import MemberUsed, member_used
from checks.native_tests.result_fields_kit import nested_of

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]


# ---------------------------------------------------------------------------------------------------------- values


def int_tuple(values: List[Int]) -> SchemaValue:
    """A tuple of ints (the C library's MOJOLEARN_VALUE_INTEGERS: `numbers` the float64 views, `exact` the int64
    elements; autograd/sequential_admit.mojo `_items` reads `exact` as ints)."""
    var views = List[Float64](capacity=len(values))
    var exact = List[Int64](capacity=len(values))
    for i in range(len(values)):  # small-loop(a tuple argument: a handful)
        views.append(Float64(values[i]))
        exact.append(Int64(values[i]))
    var v = SchemaValue(views^)
    v.exact = exact^
    return v^


def float_tuple(values: List[Float64]) -> SchemaValue:
    """A tuple of floats (MOJOLEARN_VALUE_TUPLE: `numbers` only, so read as floats)."""
    return SchemaValue(values.copy())


def ints1(a: Int) -> List[Int]:
    var out: List[Int] = [a]
    return out^


def ints2(a: Int, b: Int) -> List[Int]:
    var out: List[Int] = [a, b]
    return out^


def ints3(a: Int, b: Int, c: Int) -> List[Int]:
    var out: List[Int] = [a, b, c]
    return out^


def ints4(a: Int, b: Int, c: Int, d: Int) -> List[Int]:
    var out: List[Int] = [a, b, c, d]
    return out^


def put_ints(mut kw: Kw, key: String, values: List[Int]):
    kw.keys.append(key)
    kw.values.append(int_tuple(values))


def put_floats(mut kw: Kw, key: String, values: List[Float64]):
    kw.keys.append(key)
    kw.values.append(float_tuple(values))


def put_handle(mut kw: Kw, key: String, handle: Int):
    """An estimator keyword (a nested Sequential, a layer specification, a BatchSource, a Program): its C handle,
    with its nested description resolved as the C library resolves it (capi `_c_named`; core/verify_run.mojo
    `_ref_value`: core/member_state_ops.mojo `member_state_nested_of`). Without the description the reader refuses
    the value as "not a live estimator state of this library" (core/member_schema.mojo `_nested_one`)."""
    var handles: List[Int64] = [Int64(handle)]
    var nested = List[SchemaNested](capacity=1)
    nested.append(member_state_nested_of(Int64(handle)))
    var value = SchemaValue(SCHEMA_VALUE_ESTIMATOR, handles^, List[String]())
    value.nested = nested^
    kw.keys.append(key)
    kw.values.append(value^)


def put_handles(mut kw: Kw, key: String, handles: List[Int]):
    """An estimator-list keyword (Sequential.parallel(*branches), param_groups): the C handles in order, each with
    its nested description (`put_handle`)."""
    var words = List[Int64](capacity=len(handles))
    var nested = List[SchemaNested](capacity=len(handles))
    for i in range(len(handles)):  # small-loop(a few branches)
        words.append(Int64(handles[i]))
        nested.append(member_state_nested_of(Int64(handles[i])))
    var value = SchemaValue(SCHEMA_VALUE_ESTIMATOR_LIST, words^, List[String]())
    value.nested = nested^
    kw.keys.append(key)
    kw.values.append(value^)


def kw_int(key: String, v: Int) -> Kw:
    var kw = Kw()
    kw.put_int(key, v)
    return kw^


def kw_float(key: String, v: Float64) -> Kw:
    var kw = Kw()
    kw.put_float(key, v)
    return kw^


def kw_text(key: String, v: String) -> Kw:
    var kw = Kw()
    kw.put_text(key, v)
    return kw^


def kw_bool(key: String, v: Bool) -> Kw:
    var kw = Kw()
    kw.put_bool(key, v)
    return kw^


def kw_ints(key: String, values: List[Int]) -> Kw:
    var kw = Kw()
    put_ints(kw, key, values)
    return kw^


# ---------------------------------------------------------------------------------------------------------- arrays


struct Block(Movable):
    """A method's ARRAY BLOCK in its declared order (module note): each array's bytes, rank, shape and dtype word; an
    absent optional array is a null pointer. Alive for the call that reads it (`seal` names its lists)."""
    var bytes: List[List[UInt8]]
    var present: List[Bool]
    var ranks: List[Int64]
    var dims: List[List[Int64]]
    var dtypes: List[Int64]
    var ptrs: List[Int]
    var shapes: List[Int]
    # the arrays' names (a method whose arrays are named by the caller: load_state_dict's mapping), each a
    # NUL-terminated UTF-8 string as the C caller's `const char *const *` (sequence/sequential_member_args.mojo
    # `seq_array_key`); `named` False: no names passed (array_keys 0)
    var keys: List[List[UInt8]]
    var key_ptrs: List[Int]
    var named: Bool
    # `repeat`: array i's pointer is array same_as[i]'s (-1 or absent: its own bytes)
    var same_as: List[Int]

    def __init__(out self):
        self.bytes = List[List[UInt8]]()
        self.present = List[Bool]()
        self.ranks = List[Int64]()
        self.dims = List[List[Int64]]()
        self.dtypes = List[Int64]()
        self.ptrs = List[Int]()
        self.shapes = List[Int]()
        self.keys = List[List[UInt8]]()
        self.key_ptrs = List[Int]()
        self.named = False
        self.same_as = List[Int]()

    def count(self) -> Int:
        return len(self.present)

    def name_last(mut self, name: String):
        """Names the array appended last (every earlier unnamed array keeps an empty name)."""
        while len(self.keys) < len(self.present):  # small-loop(the block's arrays)
            self.keys.append(List[UInt8](length=1, fill=UInt8(0)))
        var b = List[UInt8](capacity=name.byte_length() + 1)
        var s = name.as_bytes()
        for i in range(len(s)):  # small-loop(the bytes of one tensor name)
            b.append(s[i])
        b.append(UInt8(0))
        self.keys[len(self.present) - 1] = b^
        self.named = True

    def raw(mut self, data: List[UInt8], dtype: Int, shape: List[Int]):
        """An array given as its bytes and MEMBER dtype word (a state_dict field handed back)."""
        self.bytes.append(data.copy())
        self.present.append(True)
        self._shape(shape)
        self.dtypes.append(Int64(dtype))

    def _shape(mut self, shape: List[Int]):
        var d = List[Int64](capacity=len(shape))
        for k in range(len(shape)):  # small-loop(an array's rank)
            d.append(Int64(shape[k]))
        self.ranks.append(Int64(len(shape)))
        self.dims.append(d^)

    def f32(mut self, values: List[Float32], shape: List[Int]):
        """A float32 array, row-major, of `shape`."""
        var b = List[UInt8](length=4 * max(len(values), 1), fill=UInt8(0))
        var p = _F32P(unsafe_from_address=Int(b.unsafe_ptr()))
        for i in range(len(values)):  # small-loop(a check's fixture values)
            p[i] = values[i]
        self.bytes.append(b^)
        self.present.append(True)
        self._shape(shape)
        self.dtypes.append(Int64(MEMBER_F32))

    def f64(mut self, values: List[Float32], shape: List[Int]):
        """The same values as a float64 array (an admission that must refuse or convert a float64 input)."""
        var b = List[UInt8](length=8 * max(len(values), 1), fill=UInt8(0))
        var p = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(b.unsafe_ptr()))
        for i in range(len(values)):  # small-loop(a check's fixture values)
            p[i] = Float64(values[i])
        self.bytes.append(b^)
        self.present.append(True)
        self._shape(shape)
        self.dtypes.append(Int64(MEMBER_F64))

    def i64(mut self, values: List[Int], shape: List[Int]):
        """An int64 array (class indices, lengths, ids), row-major, of `shape`."""
        var b = List[UInt8](length=8 * max(len(values), 1), fill=UInt8(0))
        var p = _I64P(unsafe_from_address=Int(b.unsafe_ptr()))
        for i in range(len(values)):  # small-loop(a check's fixture values)
            p[i] = Int64(values[i])
        self.bytes.append(b^)
        self.present.append(True)
        self._shape(shape)
        self.dtypes.append(Int64(MEMBER_I64))

    def absent(mut self):
        """An optional array not given (a null pointer in its declared place)."""
        self.bytes.append(List[UInt8](length=8, fill=UInt8(0)))
        self.present.append(False)
        self.ranks.append(Int64(0))
        self.dims.append(List[Int64]())
        self.dtypes.append(Int64(MEMBER_F32))

    def repeat(mut self, j: Int):
        """Array j again, at ITS address (the same caller array given twice: a parameter named by two groups)."""
        while len(self.same_as) < len(self.present):  # small-loop(the block's arrays)
            self.same_as.append(-1)
        self.bytes.append(List[UInt8](length=8, fill=UInt8(0)))
        self.present.append(True)
        self.ranks.append(self.ranks[j])
        self.dims.append(self.dims[j].copy())
        self.dtypes.append(self.dtypes[j])
        self.same_as.append(j)

    def seal(mut self, mut call: MemberCall):
        """The block's words into the call (the C library's `_block_into` for a block passed through)."""
        self.ptrs = List[Int](capacity=len(self.present))
        self.shapes = List[Int](capacity=len(self.present))
        for i in range(len(self.present)):  # small-loop(the method's arrays: a handful)
            var src = self.same_as[i] if i < len(self.same_as) else -1
            if src >= 0:
                self.ptrs.append(Int(self.bytes[src].unsafe_ptr()))
                self.shapes.append(Int(self.dims[i].unsafe_ptr()) if len(self.dims[i]) > 0 else 0)
                continue
            self.ptrs.append(Int(self.bytes[i].unsafe_ptr()) if self.present[i] else 0)
            self.shapes.append(Int(self.dims[i].unsafe_ptr()) if len(self.dims[i]) > 0 else 0)
        call.arrays = Int(self.ptrs.unsafe_ptr())
        call.array_count = len(self.present)
        call.array_ranks = Int(self.ranks.unsafe_ptr())
        call.array_shapes = Int(self.shapes.unsafe_ptr())
        call.array_dtypes = Int(self.dtypes.unsafe_ptr())
        call.array_keys = 0
        if self.named:
            while len(self.keys) < len(self.present):  # small-loop(the block's arrays)
                self.keys.append(List[UInt8](length=1, fill=UInt8(0)))
            self.key_ptrs = List[Int](capacity=len(self.keys))
            for i in range(len(self.keys)):  # small-loop(the block's arrays)
                self.key_ptrs.append(Int(self.keys[i].unsafe_ptr()))
            call.array_keys = Int(self.key_ptrs.unsafe_ptr())

    def keep(self):
        """Named after the call: every list the call read through an address stays alive past it (part 6)."""
        _ = len(self.keys)
        _ = len(self.key_ptrs)
        _ = len(self.bytes)
        _ = len(self.ranks)
        _ = len(self.dims)
        _ = len(self.dtypes)
        _ = len(self.ptrs)
        _ = len(self.shapes)


# ---------------------------------------------------------------------------------------------------------- calls


def _keep_scalars(method: SchemaMethod, call: MemberCall, mut kept: List[ResultArray]):
    """A RESULT method's SCALAR output (SCHEMA_OUT_SCALAR: Sequential.train_step's / loss_and_grads' loss) is the call's
    value word, which the C caller reads through mojolearn_member_call_named's `value` (capi/mojolearn_core_capi.mojo,
    `call.value` after the call), never a RESULT field: kept here as the float64 field named its output, as that
    caller reads it. Nothing for a method without one, or when the core already answered the field."""
    for k in range(len(method.out_names)):  # small-loop(the method's outputs: a handful)
        if method.out_kind(k) != SCHEMA_OUT_SCALAR or field_at(kept, method.out_names[k]) >= 0:
            continue
        var bytes = List[UInt8](length=8, fill=UInt8(0))
        MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(bytes.unsafe_ptr()))[] = call.value
        kept.append(ResultArray(method.out_names[k].copy(), MEMBER_F64, 0, 1, 0, bytes^))


def pc_call(handle: Int, method: String, x: List[Float32], rows: Int, cols: Int, steps: Int, kw: Kw,
            mut block: Block, seq: Bool = False) raises -> List[ResultArray]:
    """Method `method` of the state by its schema name (its op and query from the schema), with X (rows 0: none; a
    rank-3 X when steps > 1, or when `seq` and steps >= 1: a (B, 1, d) sequence, as the C API's steps word carries
    extents[1] of any rank-3 X; steps 0 or 1 without `seq` is a 2-D X), the keywords and the array block (empty:
    none); the kept RESULT fields."""
    var entry = member_state_find(handle)
    ref e = schema_estimator_ref(entry[].record.index)[]
    var which = schema_method_find(e, method)
    require(which >= 0, e.name + " has no method " + method + " in the core schema")
    var op = e.methods[which].op
    var query = e.methods[which].query
    var call = MemberCall(entry[].plan.route, entry[].state)
    if rows > 0:
        call.x = MemberMatrix(Int(x.unsafe_ptr()), rows, cols, MEMBER_F32)
        if steps > 1 or (seq and steps == 1):
            call.x.steps = steps
    else:
        call.x = MemberMatrix()
    call.y = MemberMatrix()
    call.weights = MemberMatrix()
    call.flags = 0
    if query >= 0:
        call.flags = MEMBER_FAMILY_QUERY
        call.block = query
    if block.count() > 0:
        block.seal(call)
    var kept = List[ResultArray]()
    member_host_call_result(entry[].plan, entry[].record, op, call, kw.keys, kw.values, kept)
    _keep_scalars(e.methods[which], call, kept)
    _ = len(x)
    block.keep()
    return kept^


def pc_call_raw(handle: Int, method: String, x_addr: Int, x_dtype: Int, rows: Int, cols: Int, steps: Int,
                y_addr: Int, y_rows: Int, y_cols: Int, kw: Kw, mut block: Block) raises -> List[ResultArray]:
    """`pc_call` with X of any MEMBER dtype at an address (a float64 or uint16 X the admission must refuse or convert)
    and a float32 Y view (a block's backward grad_output; y_rows 0: none). The caller keeps both buffers alive."""
    var entry = member_state_find(handle)
    ref e = schema_estimator_ref(entry[].record.index)[]
    var which = schema_method_find(e, method)
    require(which >= 0, e.name + " has no method " + method + " in the core schema")
    var call = MemberCall(entry[].plan.route, entry[].state)
    call.x = MemberMatrix(x_addr, rows, cols, x_dtype) if rows > 0 else MemberMatrix()
    if rows > 0 and steps > 1:
        call.x.steps = steps
    call.y = MemberMatrix(y_addr, y_rows, y_cols, MEMBER_F32) if y_rows > 0 else MemberMatrix()
    if y_rows > 0 and steps > 1:
        call.y.steps = steps
    call.weights = MemberMatrix()
    call.flags = 0
    if e.methods[which].query >= 0:
        call.flags = MEMBER_FAMILY_QUERY
        call.block = e.methods[which].query
    if block.count() > 0:
        block.seal(call)
    var kept = List[ResultArray]()
    member_host_call_result(entry[].plan, entry[].record, e.methods[which].op, call, kw.keys, kw.values, kept)
    _keep_scalars(e.methods[which], call, kept)
    block.keep()
    return kept^


def call_state(handle: Int, method: String, kw: Kw) raises -> Int:
    """A method whose output is a NEW STATE (allocate_state, decode_session): its C handle, minted by the one mint
    (core/member_state_ops.mojo `member_state_outputs`, as core/verify_run.mojo runs it). The caller frees it."""
    var entry = member_state_find(handle)
    ref e = schema_estimator_ref(entry[].record.index)[]
    var which = schema_method_find(e, method)
    require(which >= 0, e.name + " has no method " + method + " in the core schema")
    var call = MemberCall(entry[].plan.route, entry[].state)
    call.x = MemberMatrix()
    call.y = MemberMatrix()
    call.weights = MemberMatrix()
    call.flags = 0
    if e.methods[which].query >= 0:
        call.flags = MEMBER_FAMILY_QUERY
        call.block = e.methods[which].query
    var kept = List[ResultArray]()
    member_host_call(entry[].plan, entry[].record, e.methods[which].op, call, kw.keys, kw.values, MemberMatrix(),
                     kept)
    var made = member_state_outputs(entry, handle, e.methods[which], call, kw.keys, kw.values, 0, 0, kept)
    require(len(made) > 0, e.name + "." + method + " made no state")
    for i in range(1, len(made)):  # small-loop(the states one call made: one)
        pb_free(made[i])
    return made[0]


def used_of(handle: Int) raises -> MemberUsed:
    """What the state runs on (vendor_used / numeric_mode_used: core/member_used.mojo)."""
    var entry = member_state_find(handle)
    return member_used(entry[].plan.route)


def pc_call_refusal(handle: Int, method: String, x: List[Float32], rows: Int, cols: Int, steps: Int, kw: Kw,
                    mut block: Block) raises -> String:
    """The call's refusal words, "" when it answered."""
    try:
        _ = pc_call(handle, method, x, rows, cols, steps, kw, block)
    except error:
        return String(error)
    return String("")


def call0(handle: Int, method: String, kw: Kw) raises -> List[ResultArray]:
    """An X-less, array-less method (a layer method, configure, state_dict, save, ...)."""
    var none = List[Float32]()
    var block = Block()
    return pc_call(handle, method, none, 0, 0, 0, kw, block)


def call0_refusal(handle: Int, method: String, kw: Kw) raises -> String:
    try:
        _ = call0(handle, method, kw)
    except error:
        return String(error)
    return String("")


def pc_fit(handle: Int, x: List[Float32], rows: Int, cols: Int, steps: Int, y: List[Float32], y_cols: Int,
           codes: List[Int32], kw: Kw, mut block: Block) raises:
    """Fit on X (rows x cols float32; steps > 1: rank 3) and targets: int32 `codes` (one per row) when given, else a
    float32 `y` of y_cols columns (empty: none); the fit keywords and its array block (empty: none)."""
    var entry = member_state_find(handle)
    var call = MemberCall(entry[].plan.route, entry[].state)
    if rows > 0:
        call.x = MemberMatrix(Int(x.unsafe_ptr()), rows, cols, MEMBER_F32)
        if steps > 1:
            call.x.steps = steps
    else:
        call.x = MemberMatrix()
    if len(codes) > 0:
        # int32 labels: one per row (y_cols 0 or 1), or a (rows, y_cols) matrix (token targets)
        call.y = MemberMatrix(Int(codes.unsafe_ptr()), len(codes) // max(y_cols, 1), max(y_cols, 1), MEMBER_I32)
    elif len(y) > 0:
        call.y = MemberMatrix(Int(y.unsafe_ptr()), len(y) // max(y_cols, 1), max(y_cols, 1), MEMBER_F32)
    else:
        call.y = MemberMatrix()
    call.weights = MemberMatrix()
    call.classes = 0
    call.flags = 0
    call.fit_output = 0
    if block.count() > 0:
        block.seal(call)
    member_state_fit(entry, call, MEMBER_OP_FIT, rows, cols, kw.keys, kw.values)
    _ = len(x)
    _ = len(y)
    _ = len(codes)
    block.keep()


def pc_fit_refusal(handle: Int, x: List[Float32], rows: Int, cols: Int, steps: Int, y: List[Float32], y_cols: Int,
                   codes: List[Int32], kw: Kw, mut block: Block) raises -> String:
    try:
        pc_fit(handle, x, rows, cols, steps, y, y_cols, codes, kw, block)
    except error:
        return String(error)
    return String("")


def fit_y(handle: Int, x: List[Float32], rows: Int, cols: Int, steps: Int, y: List[Float32], y_cols: Int,
          epochs: Int, batch: Int, seed: Int) raises:
    """fit(X, y, epochs=, batch_size=, seed=) on float32 targets (batch 0: the default)."""
    var kw = Kw()
    kw.put_int("epochs", epochs)
    if batch > 0:
        kw.put_int("batch_size", batch)
    kw.put_int("seed", seed)
    var block = Block()
    pc_fit(handle, x, rows, cols, steps, y, y_cols, List[Int32](), kw, block)


def fit_codes(handle: Int, x: List[Float32], rows: Int, cols: Int, steps: Int, codes: List[Int32], epochs: Int,
              batch: Int, seed: Int) raises:
    """fit(X, labels, ...) on int32 class labels."""
    var kw = Kw()
    kw.put_int("epochs", epochs)
    if batch > 0:
        kw.put_int("batch_size", batch)
    kw.put_int("seed", seed)
    var block = Block()
    pc_fit(handle, x, rows, cols, steps, List[Float32](), 0, codes, kw, block)


def fit_y_refusal(handle: Int, x: List[Float32], rows: Int, cols: Int, steps: Int, y: List[Float32],
                  y_cols: Int) raises -> String:
    """fit(X, y, epochs=1)'s refusal words, "" when it fitted."""
    try:
        fit_y(handle, x, rows, cols, steps, y, y_cols, 1, 0, 0)
    except error:
        return String(error)
    return String("")


def predict(handle: Int, x: List[Float32], rows: Int, cols: Int, steps: Int) raises -> List[Float64]:
    """predict(X): its values widened to float64."""
    var kw = Kw()
    var block = Block()
    var out = pc_call(handle, String("predict"), x, rows, cols, steps, kw, block)
    require(len(out) > 0, "predict answered no field")
    return f64s(out[0])


def predict_lengths(handle: Int, method: String, x: List[Float32], rows: Int, cols: Int, steps: Int,
                    lengths: List[Int]) raises -> List[Float64]:
    """predict / predict_proba(X, lengths=...) (the method's array block: [0] lengths, [1] graph, [2] graph_weight)."""
    var block = Block()
    block.i64(lengths, ints1(len(lengths)))
    var out = pc_call(handle, method, x, rows, cols, steps, Kw(), block)
    require(len(out) > 0, method + " answered no field")
    return f64s(out[0])


def fit_lengths(handle: Int, x: List[Float32], rows: Int, cols: Int, steps: Int, y: List[Float32], y_cols: Int,
                codes: List[Int32], lengths: List[Int], epochs: Int, batch: Int, seed: Int) raises:
    """fit(X, y, epochs=, batch_size=, seed=, lengths=) (the fit's array block: [0] lengths)."""
    var kw = Kw()
    kw.put_int("epochs", epochs)
    if batch > 0:
        kw.put_int("batch_size", batch)
    kw.put_int("seed", seed)
    var block = Block()
    block.i64(lengths, ints1(len(lengths)))
    pc_fit(handle, x, rows, cols, steps, y, y_cols, codes, kw, block)


def predict_field(handle: Int, method: String, x: List[Float32], rows: Int, cols: Int, steps: Int,
                  kw: Kw) raises -> ResultArray:
    var block = Block()
    var out = pc_call(handle, method, x, rows, cols, steps, kw, block)
    require(len(out) > 0, method + " answered no field")
    return out[0].copy()


# ---------------------------------------------------------------------------------------------------------- results


def field_at(fields: List[ResultArray], name: String) -> Int:
    """The index of field `name`, -1 when absent."""
    for i in range(len(fields)):  # small-loop(a result's fields: a handful to a few dozen)
        if fields[i].name == name:
            return i
    return -1


def field_values(fields: List[ResultArray], name: String) raises -> List[Float64]:
    var at = field_at(fields, name)
    require(at >= 0, "no field " + name)
    return f64s(fields[at])


def field_text(fields: List[ResultArray], name: String) raises -> String:
    var at = field_at(fields, name)
    require(at >= 0, "no field " + name)
    var texts = texts_of(fields[at])
    if len(texts) == 0:
        return String("")
    return texts[0].copy()


def container_ints(fields: List[ResultArray], name: String) raises -> List[Int]:
    """A method output the core answers as a CONTAINER (core/member_host_door.mojo `_method_container`,
    core/member_container_result.mojo `member_result_container`: Session.shape a tuple of ints): the items
    "<name>.<i>" in order, their count the "@nesting" declaration of `name`."""
    var n = nested_of(fields, name)[1]
    require(n >= 0, "no container " + name)
    var out = List[Int](capacity=n)
    for i in range(n):  # small-loop(a container's items: a tensor's rank)
        var at = field_at(fields, name + "." + String(i))
        require(at >= 0, "container " + name + " has no item " + String(i))
        out.append(Int(f64s(fields[at])[0]))
    return out^


def data_names(fields: List[ResultArray]) -> List[String]:
    """The fields' names in order, the reserved "@..." form fields left out (a state_dict's keys)."""
    var out = List[String]()
    for i in range(len(fields)):  # small-loop(a result's fields)
        if not fields[i].name.startswith("@"):
            out.append(fields[i].name.copy())
    return out^


def shape_of(r: ResultArray) -> List[Int]:
    """A field's extents: rank 0 [], rank 1 [rows], rank 2 [rows, cols], rank 3+ its `shape`."""
    var out = List[Int]()
    if r.rank == 0:
        return out^
    if len(r.shape) > 0:
        for k in range(len(r.shape)):  # small-loop(a field's rank)
            out.append(r.shape[k])
        return out^
    out.append(r.rows)
    if r.rank >= 2:
        out.append(r.cols)
    return out^


def same_ints(a: List[Int], b: List[Int]) -> Bool:
    if len(a) != len(b):
        return False
    for i in range(len(a)):  # small-loop(a few ints)
        if a[i] != b[i]:
            return False
    return True


def shown_ints(a: List[Int]) -> String:
    var text = String("(")
    for i in range(len(a)):  # small-loop(a few ints)
        if i > 0:
            text += ", "
        text += String(a[i])
    return text + ")"


def all_finite(values: List[Float64]) -> Bool:
    for i in range(len(values)):  # small-loop(a check's output values)
        var v = values[i]
        if not (v == v) or v > 1.7976931348623157e308 or v < -1.7976931348623157e308:
            return False
    return True


def refused_with(said: String, words: String, what: String) raises:
    """`said` must be a refusal holding `words` (the old test's `match=`)."""
    require(said.byte_length() > 0, what + ": not refused (want '" + words + "')")
    require(has_words(said, words), what + ": refused '" + said + "', want '" + words + "'")


def accepted(said: String, what: String) raises:
    require(said.byte_length() == 0, what + ": refused '" + said + "'")


# ---------------------------------------------------------------------------------------------------------- Sequential


def seq_new(input_shape: List[Int]) raises -> Int:
    """Sequential(numeric_mode='identical', input_shape=...) (empty input_shape: None)."""
    var kw = Kw()
    kw.put_text("numeric_mode", "identical")
    if len(input_shape) > 0:
        put_ints(kw, "input_shape", input_shape)
    return pb_new(String("Sequential"), kw)


def seq_new_refusal(kw: Kw) raises -> String:
    var handle = 0
    try:
        handle = pb_new(String("Sequential"), kw)
    except error:
        return String(error)
    pb_free(handle)
    return String("")


def add_refusal(handle: Int, method: String, kw: Kw) raises -> String:
    """Layer method `method` with its keywords: the refusal words, "" when the layer was added."""
    return call0_refusal(handle, method, kw)


def add_ok(handle: Int, method: String, kw: Kw) raises:
    var said = add_refusal(handle, method, kw)
    require(said.byte_length() == 0, method + " refused: " + said)


def add0(handle: Int, method: String) raises:
    add_ok(handle, method, Kw())


def compile_refusal(handle: Int, kw: Kw) raises -> String:
    return call0_refusal(handle, String("configure"), kw)  # lane w640 (S6): compile renamed configure


def compile_ok(handle: Int, loss: String, optimizer: String, lr: Float64) raises:
    var kw = Kw()
    kw.put_text("loss", loss)
    kw.put_text("optimizer", optimizer)
    kw.put_float("lr", lr)
    var said = compile_refusal(handle, kw)
    require(said.byte_length() == 0, "compile(" + loss + ", " + optimizer + ") refused: " + said)


struct Layers(Movable):
    """`Sequential.layers` as the core answers it (module note)."""
    var names: List[String]
    var args: List[List[Int]]   # six integer arguments (code >= 9), or [arg0, arg1]
    var floats: List[Float64]

    def __init__(out self):
        self.names = List[String]()
        self.args = List[List[Int]]()
        self.floats = List[Float64]()

    def count(self) -> Int:
        return len(self.names)


def layers_of(handle: Int) raises -> Layers:
    var fields = call0(handle, String("layers"), Kw())
    var out = Layers()
    var i = 0
    while field_at(fields, String(i) + ".0") >= 0:  # driver-loop: over the model's layers
        var p = String(i)
        out.names.append(field_text(fields, p + ".0"))
        var a = List[Int]()
        if field_at(fields, p + ".3") >= 0:
            a.append(Int(field_values(fields, p + ".1")[0]))
            a.append(Int(field_values(fields, p + ".2")[0]))
            out.floats.append(field_values(fields, p + ".3")[0])
        else:
            var six = field_values(fields, p + ".1")
            for k in range(len(six)):  # small-loop(six arguments)
                a.append(Int(six[k]))
            out.floats.append(field_values(fields, p + ".2")[0])
        out.args.append(a^)
        i += 1
    return out^


def names_are(got: Layers, want: List[String], what: String) raises:
    var ok = len(got.names) == len(want)
    if ok:
        for i in range(len(want)):  # small-loop(a model's layers)
            if got.names[i] != want[i]:
                ok = False
    if not ok:
        var text = String("[")
        for i in range(len(got.names)):  # small-loop(a model's layers)
            text += got.names[i] + " "
        require(False, what + ": layers " + text + "]")


def same_layers(a: Layers, b: Layers) -> Bool:
    """`a.layers == b.layers` of the old tests: the names, the arguments and the floats, record for record."""
    if len(a.names) != len(b.names):
        return False
    for i in range(len(a.names)):  # small-loop(a model's layers)
        if a.names[i] != b.names[i] or a.floats[i] != b.floats[i] or not same_ints(a.args[i], b.args[i]):
            return False
    return True


def same_model_layers(a: Int, b: Int) raises -> Bool:
    return same_layers(layers_of(a), layers_of(b))


def spec_new(name: String, kw: Kw) raises -> Int:
    """A layer specification (Conv3d, ConvTranspose2d, ConvTranspose3d, Upsample, AFNO2D: core/schema/nn_layers.json)
    made by name."""
    return pb_new(name, kw)


def add_spec_refusal(handle: Int, spec: Int) raises -> String:
    """Sequential.append(<layer object>): the specification's handle as append's `module` (lane w640, S4: was
    add(kind))."""
    var kw = Kw()
    put_handle(kw, "module", spec)
    return call0_refusal(handle, String("append"), kw)


def state_dict(handle: Int) raises -> List[ResultArray]:
    """state_dict(): one field per tensor ('<layer>.weight' / '.bias' ...), the reserved form fields left in."""
    return call0(handle, String("state_dict"), Kw())


def state_names(handle: Int) raises -> List[String]:
    return data_names(state_dict(handle))


def state_shape(handle: Int, name: String) raises -> List[Int]:
    var fields = state_dict(handle)
    var at = field_at(fields, name)
    require(at >= 0, "state_dict has no " + name)
    return shape_of(fields[at])


def load_state_refusal(handle: Int, fields: List[ResultArray]) raises -> String:
    """load_state_dict(state) with `state` a state_dict's fields handed back as the mapping (each field a named array
    of its own dtype and shape; the reserved "@..." fields left out): the refusal words, "" when it loaded."""
    var block = Block()
    for i in range(len(fields)):  # small-loop(a model's tensors)
        if fields[i].name.startswith("@"):
            continue
        block.raw(fields[i].data, fields[i].dtype, shape_of(fields[i]))
        block.name_last(fields[i].name)
    var none = List[Float32]()
    return pc_call_refusal(handle, String("load_state_dict"), none, 0, 0, 0, Kw(), block)


def load_state(handle: Int, fields: List[ResultArray]) raises:
    var said = load_state_refusal(handle, fields)
    require(said.byte_length() == 0, "load_state_dict refused: " + said)


def params_of(handle: Int) raises -> List[Float64]:
    """params_ (the flat parameter vector) through the generic attribute read."""
    return pb_attr(handle, String("params_"))


def digest_of(handle: Int) raises -> String:
    """The state's digest (the `digest_` of the old door; core/member_digest.mojo `member_digest_hex`)."""
    var entry = member_state_find(handle)
    return member_digest_hex(entry[].plan, entry[].record, entry[].state)


def attr_or_empty(handle: Int, name: String) raises -> List[Float64]:
    """A fitted attribute, or empty when the core refuses it (not fitted / not held)."""
    try:
        return pb_attr(handle, name)
    except:
        return List[Float64]()


def step_block(x: List[Float32], x_shape: List[Int], y: List[Float32], y_codes: List[Int],
               y_shape: List[Int]) -> Block:
    """train_step / train_steps / loss_and_grads / evaluate's array block: X, y (float32, or int64 class indices
    when `y_codes` is given), lengths and target_lengths absent."""
    var block = Block()
    block.f32(x, x_shape)
    if len(y_codes) > 0:
        block.i64(y_codes, y_shape)
    else:
        block.f32(y, y_shape)
    block.absent()
    block.absent()
    return block^


def step_call(handle: Int, method: String, x: List[Float32], x_shape: List[Int], y: List[Float32],
              y_codes: List[Int], y_shape: List[Int], seed: Int) raises -> List[ResultArray]:
    """train_step / train_steps / loss_and_grads / evaluate(X, y, seed=seed) (seed < 0: not given)."""
    var block = step_block(x, x_shape, y, y_codes, y_shape)
    var kw = Kw()
    if method != "evaluate":
        kw.put_int("seed", seed)
    var none = List[Float32]()
    return pc_call(handle, method, none, 0, 0, 0, kw, block)


def step_refusal(handle: Int, method: String, x: List[Float32], x_shape: List[Int], y: List[Float32],
                 y_codes: List[Int], y_shape: List[Int], seed: Int) raises -> String:
    try:
        _ = step_call(handle, method, x, x_shape, y, y_codes, y_shape, seed)
    except error:
        return String(error)
    return String("")


def scratch_path(name: String) -> String:
    """A per-process scratch file (the training checks' form: TMPDIR, the pid, the name)."""
    var base = getenv("TMPDIR", "/tmp")
    return base + "/mojolearn-parity-c-" + String(external_call["getpid", Int32]()) + "-" + name


def drop_file(path: String):
    try:
        remove(path)
    except:
        pass


def save_model(handle: Int, path: String, optimizer: Bool = True) raises:
    """Sequential.save(path, optimizer=...) (lane w685: the one writer; save_checkpoint was optimizer=True, export was
    optimizer=False). The keyword is sent only when False, as a caller who keeps the default writes it."""
    var kw = kw_text("path", path)
    if not optimizer:
        kw.put_bool("optimizer", False)
    _ = call0(handle, String("save"), kw)


def load_model(path: String) raises -> Int:
    """Sequential.load(path) (a named constructor of the schema; lane w685: from_checkpoint, its second name,
    removed)."""
    var kw = kw_text("path", path)
    kw.put_text("numeric_mode", "identical")
    return pb_new(String("Sequential.load"), kw)


# ---------------------------------------------------------------------------------------------------------- data


def grid(n: Int, step: Int, modulus: Int, denom: Int) -> List[Float32]:
    """n small dyadic values ((i * step) mod modulus - modulus / 2) / denom: a deterministic fixture."""
    var v = List[Float32](length=n, fill=Float32(0))
    for i in range(n):  # small-loop(fixture)
        v[i] = Float32((i * step) % modulus - modulus // 2) / Float32(denom)
    return v^


def labels(n: Int, classes: Int) -> List[Int32]:
    var v = List[Int32](length=n, fill=Int32(0))
    for i in range(n):  # small-loop(fixture)
        v[i] = Int32((i * 7 + i // 3) % classes)
    return v^


def same64(a: List[Float64], b: List[Float64]) -> Bool:
    if len(a) != len(b):
        return False
    for i in range(len(a)):  # small-loop(a check's values)
        if a[i] != b[i]:
            return False
    return True
