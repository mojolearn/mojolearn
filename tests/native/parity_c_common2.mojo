# SPDX-License-Identifier: Apache-2.0
"""The second helper module of the parity_c_* checks, LINKED (lane w22-core, 2026-12-12; helper module, no `main`).

Was src/checks/native_tests/parity_c_common2.mojo (lane checks-c, 2026-12-09, second run), which ran sessions, programs,
functions and the shard seal in place (core/function_route.mojo, core/member_host_door.mojo, autograd/batch_source.mojo
`batch_source_seal`, core/native_archive_npy_header.mojo, core/native_json_value.mojo). Here the same helpers, under the
same names, reach the BUILT C library through the Mojo adapter (native.parity_c_common's one call), and the test-side
forms are written once in tests/native:

  1. SESSIONS AND PROGRAMS. A Session made by name with `record`; its tensors are the ids `tensor` / `ids` / `full`
     answer; `capture` / `load_program` are STATE OUTPUTS (a Program state holding its session, minted by the C entry:
     parity_c_common.mojo `call_state`); a Program is driven by `run` with its inputs as the variadic array block
     (fields "outputs.<k>"), `save(path, verify=)`, `inspect()` (a JSON text).
  2. FUNCTIONS BY NAME. A schema function is run through mojolearn_function_call by its path (mojo_api/functions.mojo
     `function_id`): the arrays of a `Block` under the caller's keys (in place: an array the function writes is read
     back from `block.bytes`), the visible SCALAR outputs as rank-0 float64 fields (unless the RESULT holds them), then
     every RESULT field in order; a state output is the field's last int64 word (`fn_state`).
  3. FILE FIXTURES. Written by the check into a scratch directory of its own (native.parity_a_files: `scratch_dir`,
     `drop_dir`, `write_bytes`, the npy writer), removed after; the batch-shard directory of the streamed fits
     (FORMAT `mojolearn-batch-shards v1`) sealed through the public function `ops.BatchSource.seal` (the product's own
     seal, as a caller seals it: no copy of its digests here).
  4. OPTIMIZER ARRAYS. The training optimizers hold the CALLER's float32 arrays (bind_params' variadic block, step's
     params then gradients, written in place); `OptArrays` keeps those bytes alive across calls and reads them back.
  5. JSON. A method's JSON text (BatchSource.state_dict, a stream's info) read by `JsonText`: a small test-side reader
     of one object's members (numbers, true / false / null, strings, arrays of numbers, nested values skipped whole).

Every helper names its input lists again after the call that read them through an address (AGENTS.md part 6).
Serial by nature: one state is used from one thread; each helper is one call.
"""
from checks.native_tests.testsuite_base import require
from native.parity_b_common import Kw, ResultArray, pb_new, pb_free, f64s, texts_of, _adopt, _give_back, _field
from native.parity_c_common import (
    Block, pc_call, call0, call0_refusal, call_state, field_at, put_ints, put_handle, put_handles, kw_int, kw_text,
    kw_bool, int_tuple, container_ints, _block_call, pc_call_result,
)
from native.parity_a_files import (
    scratch_dir, drop_dir, write_bytes, write_text, read_bytes, npy_f32, npy_i64, text_bytes, pb_varint_put, pb_key,
    pb_int, pb_bytes, pb_str, pb_float, pb_packed,
)
from mojo_api.member import NamedOutputs
from mojo_api.functions import function_id, _function_meta
from mojo_api.values import MemberMatrix, SchemaValue
from mojo_api.capi_extern import (
    MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64, CAPI_DTYPE_TEXT, SCHEMA_VALUE_DICT, SCHEMA_VALUE_BYTES,
    SCHEMA_VALUE_TEXT, mojolearn_function_call,
)
from mojo_api.capi_pack import c_named, capi_check

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]
comptime RESULT_DTYPE_TEXT = CAPI_DTYPE_TEXT  # (the old module's name for MOJOLEARN_DTYPE_TEXT)


# ---------------------------------------------------------------------------------------------------------- bytes


def same_bytes(a: List[UInt8], b: List[UInt8]) -> Bool:
    """Word for word (the old tests' `tobytes() ==` / `view(np.uint32)` compares)."""
    if len(a) != len(b):
        return False
    for i in range(len(a)):  # small-loop(a check's output bytes: at most a few hundred)
        if a[i] != b[i]:
            return False
    return True


def f32_words(data: List[UInt8]) -> List[Float32]:
    """A float32 field's bytes as its values."""
    var n = len(data) // 4
    var out = List[Float32](capacity=n)
    var p = _F32P(unsafe_from_address=Int(data.unsafe_ptr()))
    for i in range(n):  # small-loop(a check's output values)
        out.append(p[i])
    _ = len(data)
    return out^


def bytes_of_f32(values: List[Float32]) -> List[UInt8]:
    """Float32 values as their bytes (an expected answer compared word for word)."""
    var b = List[UInt8](length=4 * len(values), fill=UInt8(0))
    var p = _F32P(unsafe_from_address=Int(b.unsafe_ptr()))
    for i in range(len(values)):  # small-loop(a check's expected values)
        p[i] = values[i]
    return b^


def slice_bytes(data: List[UInt8], first_word: Int, words: Int) -> List[UInt8]:
    """Words [first_word, first_word + words) of a float32 field's bytes (one step of a (T, ...) output)."""
    var out = List[UInt8](capacity=4 * words)
    for i in range(4 * first_word, 4 * (first_word + words)):  # small-loop(one step's bytes)
        out.append(data[i])
    return out^


def count_text(text: String, words: String) -> Int:
    """How many times `words` occurs in `text` (an inspect report's node names)."""
    var n = 0
    var at = text.find(words)
    while at >= 0:  # small-loop(a report's occurrences: a handful)
        n += 1
        at = text.find(words, at + words.byte_length())
    return n


# ---------------------------------------------------------------------------------------------------------- Session


def ses_new(record: Bool) raises -> Int:
    """ops.Session(record=record), numeric_mode 'identical'."""
    var kw = kw_bool("record", record)
    kw.put_text("numeric_mode", "identical")
    return pb_new(String("Session"), kw)


def first_int(fields: List[ResultArray]) raises -> Int:
    require(len(fields) > 0, "the operation answered no tensor")
    return Int(f64s(fields[0])[0])


def ids_named(fields: List[ResultArray], name: String) raises -> List[Int]:
    """Field `name`'s ids (a "tensors" output: put_ids; one id: put_int)."""
    var at = field_at(fields, name)
    require(at >= 0, "no field " + name)
    var v = f64s(fields[at])
    var out = List[Int](capacity=len(v))
    for i in range(len(v)):  # small-loop(a call's output ids: a few)
        out.append(Int(v[i]))
    return out^


def session_column(shape: List[Int]) -> List[Int]:
    """lane w642 (PyTorch alignment N5): a rank-1 host array is now an (n,) tensor, as torch.tensor; the checks that
    build Session tensors here were written when it was an (n, 1) column, so a rank-1 shape is sent as that column and
    every check keeps what it tested (the (n,) reading has its own verify lanes)."""
    if len(shape) != 1:
        return shape.copy()
    var col: List[Int] = [shape[0], 1]
    return col^


def t32(s: Int, values: List[Float32], shape: List[Int]) raises -> Int:
    """Session.tensor(values) (requires_grad False)."""
    var block = Block()
    block.f32(values, session_column(shape))
    var none = List[Float32]()
    return first_int(pc_call(s, String("tensor"), none, 0, 0, 0, Kw(), block))


def t32g(s: Int, values: List[Float32], shape: List[Int]) raises -> Int:
    """Session.tensor(values, requires_grad=True)."""
    var block = Block()
    block.f32(values, session_column(shape))
    var none = List[Float32]()
    return first_int(pc_call(s, String("tensor"), none, 0, 0, 0, kw_bool("requires_grad", True), block))


def t_ids(s: Int, values: List[Int], shape: List[Int]) raises -> Int:
    """Session.ids(values) (int64)."""
    var block = Block()
    block.i64(values, session_column(shape))
    var none = List[Float32]()
    return first_int(pc_call(s, String("ids"), none, 0, 0, 0, Kw(), block))


def count_of_shape(shape: List[Int]) -> Int:
    var n = 1
    for k in range(len(shape)):  # small-loop(a shape's rank)
        n *= shape[k]
    return n


def filled(shape: List[Int], v: Float32) -> List[Float32]:
    return List[Float32](length=count_of_shape(shape), fill=v)


def t_fill(s: Int, shape: List[Int], v: Float32) raises -> Int:
    return t32(s, filled(shape, v), shape)


def t_full(s: Int, shape: List[Int], v: Float64) raises -> Int:
    """Session.full(shape, value)."""
    var kw = Kw()
    put_ints(kw, "shape", shape)
    kw.put_float("value", v)
    return first_int(call0(s, String("full"), kw))


def op(s: Int, method: String, kw: Kw) raises -> Int:
    """An operation answering one tensor ("result", or its first field)."""
    return first_int(call0(s, method, kw))


def op_fields(s: Int, method: String, kw: Kw) raises -> List[ResultArray]:
    return call0(s, method, kw)


def op_refusal(s: Int, method: String, kw: Kw) raises -> String:
    return call0_refusal(s, method, kw)


def kx(key: String, h: Int) -> Kw:
    return kw_int(key, h)


def kab(a: Int, b: Int) -> Kw:
    """A Session binary operation's two tensors, by torch's names (input, other; lane w642, N6)."""
    var k = kw_int("input", a)
    k.put_int("other", b)
    return k^


def numpy_bytes(s: Int, h: Int) raises -> List[UInt8]:
    """Session.numpy(h)'s bytes (float32, or the ids' own dtype)."""
    var fields = call0(s, String("numpy"), kw_int("h", h))
    var at = field_at(fields, String("array"))
    require(at >= 0, "numpy answered no array")
    return fields[at].data.copy()


def numpy_f32(s: Int, h: Int) raises -> List[Float32]:
    return f32_words(numpy_bytes(s, h))


def grad_bytes(s: Int, h: Int) raises -> List[UInt8]:
    """Session.grad(h)'s bytes."""
    var fields = call0(s, String("grad"), kw_int("h", h))
    var at = field_at(fields, String("array"))
    require(at >= 0, "grad answered no array")
    return fields[at].data.copy()


def t_shape(s: Int, h: Int) raises -> List[Int]:
    """Session.shape(h): the core answers it as a TUPLE of ints (fields "shape.<i>", `container_ints`)."""
    return container_ints(call0(s, String("shape"), kw_int("h", h)), String("shape"))


def backward(s: Int, loss: Int, create_graph: Bool) raises:
    var kw = kw_int("loss", loss)
    if create_graph:
        kw.put_bool("create_graph", True)
    _ = call0(s, String("backward"), kw)


def backward_refusal(s: Int, loss: Int, create_graph: Bool) raises -> String:
    try:
        backward(s, loss, create_graph)
    except error:
        return String(error)
    return String("")


def t_sum(s: Int, h: Int) raises -> Int:
    return op(s, "sum", kx("input",h))


def t_scale(s: Int, h: Int, factor: Float64) raises -> Int:
    var k = kx("input",h)
    k.put_float("factor", factor)
    return op(s, "scale", k)


# ---------------------------------------------------------------------------------------------------------- Program


def prog_capture(s: Int, inputs: List[Int], outputs: List[Int]) raises -> Int:
    """Session.capture(inputs=, outputs=): the Program state (the caller frees it before its session)."""
    var kw = Kw()
    put_ints(kw, "inputs", inputs)
    put_ints(kw, "outputs", outputs)
    return call_state(s, String("capture"), kw)


def prog_run_kw(p: Int, mut block: Block, kw: Kw) raises -> List[ResultArray]:
    """Program.run(*arrays, **kw): the block holds the inputs in capture order."""
    var none = List[Float32]()
    return pc_call(p, String("run"), none, 0, 0, 0, kw, block)


def prog_run(p: Int, mut block: Block) raises -> List[ResultArray]:
    return prog_run_kw(p, block, Kw())


def prog_out(fields: List[ResultArray], k: Int) raises -> List[UInt8]:
    """Output k's bytes ("outputs.<k>": the per-output LIST the core answers)."""
    var at = field_at(fields, "outputs." + String(k))
    require(at >= 0, "the program answered no output" + String(k))
    return fields[at].data.copy()


def prog_save(p: Int, path: String, verify: Bool) raises:
    """Program.save(path, verify=verify) (verify True also writes <path>.verify.json)."""
    var kw = kw_text("path", path)
    kw.put_bool("verify", verify)
    _ = call0(p, String("save"), kw)


def prog_load(s: Int, path: String) raises -> Int:
    """Session.load_program(path): the Program state (holding `s`)."""
    return call_state(s, String("load_program"), kw_text("path", path))


def prog_inspect(p: Int) raises -> String:
    """Program.inspect(): its JSON report text."""
    var fields = call0(p, String("inspect"), Kw())
    require(len(fields) > 0, "inspect answered nothing")
    var texts = texts_of(fields[0])
    require(len(texts) > 0, "inspect answered no text")
    return texts[0].copy()


def free_all(handles: List[Int]):
    """Free states in the order given (programs before the sessions they hold)."""
    for i in range(len(handles)):  # small-loop(a check's states: a few)
        if handles[i] != 0:
            pb_free(handles[i])


# ---------------------------------------------------------------------------------------------------------- functions


def fn_call(name: String, kw: Kw, array_keys: List[String], mut block: Block) raises -> List[ResultArray]:
    """Schema function `name` run by its path with `kw` and the arrays of `block` under `array_keys` (a list array: its
    key once per item): ONE mojolearn_function_call; the visible SCALAR outputs (the call's values buffer, in order) as
    rank-0 float64 fields unless the RESULT holds them, then every RESULT field in order (the RESULT freed with the
    answer). An array the function writes in place (clip_grad_norm_'s grads) is read back from `block.bytes`."""
    var id = function_id(name)
    var meta = _function_meta(id)
    var n_scalars = 0
    for k in range(len(meta[].kinds)):  # small-loop(the function's visible outputs)
        if meta[].kinds[k] == 0:  # MOJOLEARN_OUTPUT_KIND_SCALAR
            n_scalars += 1
    var scalars = List[Float64](length=max(n_scalars, 1), fill=0.0)
    var c = c_named(kw.keys, kw.values)
    var arrays = block.carrays_named(array_keys)
    var result = Array[Int64, 1](fill=Int64(0))
    capi_check(mojolearn_function_call(
        id, c.n, c.keys_at(), c.kinds_at(), c.numbers_at(), c.integers_at(), c.texts_at(), c.tuples_at(),
        c.handles_at(), arrays.n, arrays.keys_at(), arrays.ptrs_at(), arrays.ranks_at(), arrays.shapes_at(),
        arrays.dtypes_at(), 0, 0, 0, 0, 0, Int(scalars.unsafe_ptr()), n_scalars, Int(result.unsafe_ptr())))
    _ = c.n
    _ = arrays.n
    block.keep()
    var answer = NamedOutputs(0.0, Int(result[0]))
    var names = answer.names()
    var out = List[ResultArray]()
    var s = 0
    for k in range(len(meta[].kinds)):  # small-loop(the visible outputs)
        if meta[].kinds[k] != 0:
            continue
        var value = scalars[s]
        s += 1
        var held = False
        for q in range(len(names)):  # small-loop(the RESULT's fields)
            held = held or names[q] == meta[].names[k]
        if held or not (value == value):  # (an absent scalar keeps its place as NaN)
            continue
        var word = List[UInt8](length=8, fill=UInt8(0))
        MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(word.unsafe_ptr()))[] = value
        out.append(ResultArray(meta[].names[k].copy(), MEMBER_F64, 0, 1, 0, word^))
    for k in range(len(names)):  # small-loop(the RESULT's fields: a handful)
        out.append(_field(names[k], answer.dtype_of(names[k]), answer.shape_of(names[k]), answer.bytes_of(names[k])))
    _ = len(scalars)
    return out^


def fn_fields(name: String, kw: Kw) raises -> List[ResultArray]:
    """Schema function `name` run by its path with `kw` and no arrays (`fn_call`)."""
    var block = Block()
    return fn_call(name, kw, List[String](), block)


def fn_call_refusal(name: String, kw: Kw, array_keys: List[String], mut block: Block) raises -> String:
    try:
        _ = fn_call(name, kw, array_keys, block)
    except error:
        return String(error)
    return String("")


def fn_refusal(name: String, kw: Kw) raises -> String:
    try:
        _ = fn_fields(name, kw)
    except error:
        return String(error)
    return String("")


def fn_state(name: String, kw: Kw, field: String) raises -> Int:
    """A function whose output `field` is a STATE (import_model's program): its handle (the field's last int64 of its
    (family, handle) row), owned by the check."""
    var fields = fn_fields(name, kw)
    var at = field_at(fields, field)
    require(at >= 0 and len(fields[at].data) >= 8, name + " answered no state " + field)
    var p = _I64P(unsafe_from_address=Int(fields[at].data.unsafe_ptr()))
    var handle = Int(p[len(fields[at].data) // 8 - 1])
    _ = len(fields)
    require(handle != 0, name + " answered state 0")
    return handle


# ---------------------------------------------------------------------------------------------------------- shards


comptime SHARD_F = 2
comptime SHARD_LONGEST = 4


def shard_lengths(k: Int) -> List[Int]:
    """The old test's LENGTHS: shard 0 (1, 3, 2, 4), shard 1 (2, 1, 3) (test_stream_fits_boundary)."""
    if k == 0:
        var a: List[Int] = [1, 3, 2, 4]
        return a^
    var b: List[Int] = [2, 1, 3]
    return b^


def batch_source_seal(root: String) raises -> Int:
    """BatchSource.seal(root): the public function `ops.BatchSource.seal` (its `result`: the shards sealed)."""
    var fields = fn_fields(String("ops.BatchSource.seal"), kw_text("path", root))
    var at = field_at(fields, String("result"))
    require(at >= 0, "BatchSource.seal answered no count")
    return Int(f64s(fields[at])[0])


def shards_write(root: String, targets: String, width: Int, seal: Bool, scale: Float32) raises -> String:
    """test_stream_fits_boundary `_shards`: two shards of 7 records (lengths 1 to 4, F = 2) with a target row each:
    "dense" (width floats, (i % 5) / 5), "classes" (one class index (i + k) % 3) or "steps" (width floats a step,
    padded to the longest record); steps element i of shard k = scale * (i % 7 - 3) / 4 + k. Sealed when `seal`
    (`batch_source_seal`, the old `BatchSource.seal(root) == 2`). Its directory."""
    var index = String("mojolearn-batch-shards v1\n")
    for k in range(2):  # small-loop(two shards)
        var lengths = shard_lengths(k)
        var n = len(lengths)
        var total = 0
        var offsets = List[Int64]()
        offsets.append(0)
        for r in range(n):  # small-loop(a shard's records)
            total += lengths[r]
            offsets.append(Int64(total))
        var steps = List[Float32](capacity=total * SHARD_F)
        for i in range(total * SHARD_F):  # small-loop(a shard's step values)
            steps.append(scale * Float32(i % 7 - 3) / Float32(4.0) + Float32(k))
        var t = List[Float32]()
        var t_cols = 1
        if targets == "dense":
            t_cols = width
            for i in range(n * width):  # small-loop(the targets)
                t.append(Float32(i % 5) / Float32(5.0))
        elif targets == "classes":
            for i in range(n):  # small-loop(the targets)
                t.append(Float32((i + k) % 3))
        else:
            t_cols = width * SHARD_LONGEST
            for i in range(n * t_cols):  # small-loop(the targets)
                t.append(Float32(i % 5) / Float32(5.0))
        var p = root + "/p" + String(k)
        var steps_shape: List[Int] = [total, SHARD_F]
        var off_shape: List[Int] = [n + 1]
        var t_shape: List[Int] = [n, t_cols]
        write_bytes(p + ".steps.npy", npy_f32(steps_shape, steps))
        write_bytes(p + ".offsets.npy", npy_i64(off_shape, offsets))
        write_bytes(p + ".targets.npy", npy_f32(t_shape, t))
        index += "shard p" + String(k) + "\n"
    write_text(root + "/index.txt", index)
    if seal:
        var sealed = batch_source_seal(root)
        require(sealed == 2, "BatchSource.seal answered " + String(sealed) + " shards, want 2")
    return root


def source_kw(root: String) -> Kw:
    """test_stream_fits_boundary `_source`: BatchSource(root, 2, inputs=('steps',), target='targets', shuffle=True,
    seed=5, bucket_batches=2)."""
    var kw = kw_text("path", root)
    kw.put_int("batch_size", 2)
    var inputs: List[String] = ["steps"]
    kw.put_texts("inputs", inputs)
    kw.put_text("target", "targets")
    kw.put_bool("shuffle", True)
    kw.put_int("seed", 5)
    kw.put_int("bucket_batches", 2)
    return kw^


def source_new(root: String) raises -> Int:
    return pb_new(String("BatchSource"), source_kw(root))


def source_state(src: Int) raises -> String:
    """BatchSource.state_dict()'s JSON text."""
    var fields = call0(src, String("state_dict"), Kw())
    require(len(fields) > 0, "state_dict answered nothing")
    var texts = texts_of(fields[0])
    require(len(texts) > 0, "state_dict answered no text")
    return texts[0].copy()


# ---------------------------------------------------------------------------------------------------------- ONNX files


# A small ONNX model writer (the old tests/custom_models/_onnx_fixture.py): the protobuf wire format for the fields the
# importer reads (field numbers of onnx/onnx.proto3; the wire writers are native.parity_a_files' pb_*).
comptime ONNX_F32 = 1
comptime ONNX_I64 = 7
comptime ONNX_BOOL = 9


def onnx_tensor(name: String, dtype: Int, shape: List[Int], raw: List[UInt8]) -> List[UInt8]:
    """TensorProto: dims (1, packed), data_type (2), name (8), raw_data (9)."""
    var dst = List[UInt8]()
    if len(shape) > 0:
        pb_packed(dst, 1, shape)
    pb_int(dst, 2, dtype)
    pb_str(dst, 8, name)
    pb_bytes(dst, 9, raw)
    return dst^


def onnx_f32(name: String, shape: List[Int], values: List[Float32]) -> List[UInt8]:
    return onnx_tensor(name, ONNX_F32, shape, bytes_of_f32(values))


def onnx_i64(name: String, shape: List[Int], values: List[Int]) -> List[UInt8]:
    var raw = List[UInt8](length=8 * len(values), fill=UInt8(0))
    var p = _I64P(unsafe_from_address=Int(raw.unsafe_ptr()))
    for i in range(len(values)):  # small-loop(a few ints)
        p[i] = Int64(values[i])
    return onnx_tensor(name, ONNX_I64, shape, raw)


def onnx_value_info(name: String, dtype: Int, shape: List[Int]) -> List[UInt8]:
    """ValueInfoProto: name (1), type (2) = TypeProto{tensor_type (1) = {elem_type (1), shape (2)}}; a dim of -1 is
    the symbolic dim 'n' (dim_param, 2), else dim_value (1)."""
    var dims = List[UInt8]()
    for k in range(len(shape)):  # small-loop(a rank)
        var dim = List[UInt8]()
        if shape[k] < 0:
            pb_str(dim, 2, String("n"))
        else:
            pb_int(dim, 1, shape[k])
        pb_bytes(dims, 1, dim)
    var tt = List[UInt8]()
    pb_int(tt, 1, dtype)
    pb_bytes(tt, 2, dims)
    var ty = List[UInt8]()
    pb_bytes(ty, 1, tt)
    var dst = List[UInt8]()
    pb_str(dst, 1, name)
    pb_bytes(dst, 2, ty)
    return dst^


def onnx_attr_int(name: String, v: Int) -> List[UInt8]:
    """AttributeProto INT: name (1), type (20) = 2, i (3)."""
    var dst = List[UInt8]()
    pb_str(dst, 1, name)
    pb_int(dst, 20, 2)
    pb_int(dst, 3, v)
    return dst^


def onnx_attr_ints(name: String, values: List[Int]) -> List[UInt8]:
    """AttributeProto INTS: type 7, ints (8, packed)."""
    var dst = List[UInt8]()
    pb_str(dst, 1, name)
    pb_int(dst, 20, 7)
    pb_packed(dst, 8, values)
    return dst^


def onnx_attr_str(name: String, v: String) -> List[UInt8]:
    """AttributeProto STRING: type 3, s (4)."""
    var dst = List[UInt8]()
    pb_str(dst, 1, name)
    pb_int(dst, 20, 3)
    pb_str(dst, 4, v)
    return dst^


def onnx_node(op_type: String, inputs: List[String], outputs: List[String], name: String,
              attrs: List[List[UInt8]]) -> List[UInt8]:
    """NodeProto: input (1), output (2), name (3), op_type (4), attribute (5)."""
    var dst = List[UInt8]()
    for i in range(len(inputs)):  # small-loop(a node's inputs)
        pb_str(dst, 1, inputs[i])
    for i in range(len(outputs)):  # small-loop(a node's outputs)
        pb_str(dst, 2, outputs[i])
    if name.byte_length() > 0:
        pb_str(dst, 3, name)
    pb_str(dst, 4, op_type)
    for i in range(len(attrs)):  # small-loop(a node's attributes)
        pb_bytes(dst, 5, attrs[i])
    return dst^


def onnx_model(nodes: List[List[UInt8]], inits: List[List[UInt8]], inputs: List[List[UInt8]],
               outputs: List[List[UInt8]]) -> List[UInt8]:
    """ModelProto (ir_version 8, opset 17): graph (7) = node (1), name (2), initializer (5), input (11),
    output (12) (the old `make_model`)."""
    var g = List[UInt8]()
    for i in range(len(nodes)):  # small-loop(a fixture's nodes)
        pb_bytes(g, 1, nodes[i])
    pb_str(g, 2, String("fixture"))
    for i in range(len(inits)):  # small-loop(a fixture's initializers)
        pb_bytes(g, 5, inits[i])
    for i in range(len(inputs)):  # small-loop(the graph's inputs)
        pb_bytes(g, 11, inputs[i])
    for i in range(len(outputs)):  # small-loop(the graph's outputs)
        pb_bytes(g, 12, outputs[i])
    var m = List[UInt8]()
    pb_int(m, 1, 8)
    pb_str(m, 2, String("mojolearn-test"))
    var opset = List[UInt8]()
    pb_str(opset, 1, String(""))
    pb_int(opset, 2, 17)
    pb_bytes(m, 8, opset)
    pb_bytes(m, 7, g)
    return m^


def import_model(path: String) raises -> Int:
    """importers.import_model(path): the ImportedProgram state."""
    var kw = kw_text("source", path)
    kw.put_text("numeric_mode", "identical")
    return fn_state(String("import_model"), kw, String("program"))


# ---------------------------------------------------------------------------------------------------------- optimizers


struct OptArrays(Movable):
    """A training optimizer's caller arrays (module note 4): the params (bound once, stepped in place) and their
    shapes, alive for the optimizer's life."""
    var params: List[List[Float32]]
    var shapes: List[List[Int]]

    def __init__(out self):
        self.params = List[List[Float32]]()
        self.shapes = List[List[Int]]()

    def add(mut self, values: List[Float32], shape: List[Int]):
        self.params.append(values.copy())
        self.shapes.append(shape.copy())

    def count(self) -> Int:
        return len(self.params)

    def block(self) -> Block:
        """The params as a block (float32, in order)."""
        var b = Block()
        for j in range(len(self.params)):  # small-loop(a check's parameter arrays: a few)
            b.f32(self.params[j], self.shapes[j])
        return b^

    def take(mut self, block: Block):
        """The params back from a block the call wrote in place (its first `count` arrays)."""
        for j in range(len(self.params)):  # small-loop(a check's parameter arrays)
            self.params[j] = f32_words(block.bytes[j])


def opt_new(name: String, kw: Kw) raises -> Int:
    return pb_new(name, kw)


def opt_bind(h: Int, arrays: OptArrays, groups: List[Int]) raises:
    """bind_params(*params, groups=...) (groups empty: None)."""
    var block = arrays.block()
    var kw = Kw()
    if len(groups) > 0:
        put_handles(kw, "groups", groups)
    var none = List[Float32]()
    _ = pc_call(h, String("bind_params"), none, 0, 0, 0, kw, block)


def opt_bind_refusal(h: Int, arrays: OptArrays, groups: List[Int]) raises -> String:
    try:
        opt_bind(h, arrays, groups)
    except error:
        return String(error)
    return String("")


def opt_step(h: Int, mut arrays: OptArrays, mut grads: List[List[Float32]], max_norm: Float64) raises -> List[Float64]:
    """step(grads, max_norm=) (max_norm < 0: None): the params written in place into `arrays`, the gradients (scaled
    in place by a clip) into `grads`; the total_norm field's values (empty: None)."""
    var block = arrays.block()
    for j in range(len(grads)):  # small-loop(one gradient per parameter)
        var shape = List[Int](length=1, fill=len(grads[j]))
        if j < arrays.count():
            shape = arrays.shapes[j].copy()
        block.f32(grads[j], shape)
    var kw = Kw()
    if max_norm >= 0.0:
        kw.put_float("max_norm", max_norm)
    # lane w60-optim (box job cpc1-0003 "step() with no max_norm reported a norm"): the RESULT only. pc_call made a
    # total_norm of the call's value word (0.0) when the core put none; the schema marks total_norm absent_is_none
    # (core/schema/nn_optim.json step), and the member puts it only when the clip ran (training/optim_member.mojo
    # `_step_torch`), so no field is None, as the adapters read it
    var fields = pc_call_result(h, String("step"), kw, block)
    arrays.take(block)
    for j in range(len(grads)):  # small-loop(one gradient per parameter)
        grads[j] = f32_words(block.bytes[arrays.count() + j])
    var at = field_at(fields, String("total_norm"))
    if at < 0:
        return List[Float64]()
    return f64s(fields[at])


def opt_step_refusal(h: Int, mut arrays: OptArrays, mut grads: List[List[Float32]], max_norm: Float64) raises -> String:
    try:
        _ = opt_step(h, arrays, grads, max_norm)
    except error:
        return String(error)
    return String("")


def group_new(kw: Kw) raises -> Int:
    """nn.ParamGroup(**kw) (a param_groups dict, lifted)."""
    return pb_new(String("ParamGroup"), kw)


def group_params(count: Int) -> Kw:
    """A group dict {'params': <its `count` arrays>} for a training optimizer: the arrays ride in the block in group
    order and the group names how many."""
    var ids = List[Int](capacity=count)
    for i in range(count):  # small-loop(a group's arrays)
        ids.append(i)
    var kw = Kw()
    kw.keys.append("params")
    kw.values.append(int_tuple(ids))
    return kw^


def state_fields(h: Int) raises -> List[ResultArray]:
    """state_dict()'s named fields (an optimizer's t, exp_avg, ... ; grouped: state.<g>.* and param_groups.<g>.*)."""
    return call0(h, String("state_dict"), Kw())


# ---------------------------------------------------------------------------------------------------------- dicts


def dict_value(keys: List[String], numbers: List[Float64], texts: List[String]) -> SchemaValue:
    """A DICT value as the C library decodes a dict with text keys: `keys`, their numbers, and (a text value) their
    texts, parallel (an empty `texts`: numbers only)."""
    var v = SchemaValue(SCHEMA_VALUE_DICT, numbers.copy(), 0, keys.copy())
    v.texts = texts.copy()
    return v^


def _moment_name(name: String) -> Bool:
    """An optimizer state_dict's array leaves (found by name): torch's per-parameter buffer names (lane w655, task O:
    the state_dicts are torch's layout, state.<i>.<buffer>; buf_initialized went with the flat layout)."""
    var buffers: List[String] = ["exp_avg", "exp_avg_sq", "max_exp_avg_sq", "momentum_buffer", "square_avg",
                                 "grad_avg", "sum", "exp_inf", "row_var", "col_var", "variance",
                                 "acc_delta"]
    for k in range(len(buffers)):  # small-loop(the buffer names)
        if name.endswith("." + buffers[k]):
            return True
    return False


def _shape_of_field(r: ResultArray) -> List[Int]:
    var dst = List[Int]()
    if r.rank == 0:
        return dst^
    if len(r.shape) > 0:
        for k in range(len(r.shape)):  # small-loop(a field's rank)
            dst.append(r.shape[k])
        return dst^
    dst.append(r.rows)
    if r.rank >= 2:
        dst.append(r.cols)
    return dst^


def flat_dict(fields: List[ResultArray], arrays: Bool, mut block: Block) -> SchemaValue:
    """A state_dict's fields handed back as Python's flattened dict (a list's items numbered '<key>.<k>'): every
    numeric leaf into the DICT; with `arrays`, the moment arrays (`_moment_name`) into `block` by name instead. The
    '@' form fields are left out."""
    var keys = List[String]()
    var numbers = List[Float64]()
    for i in range(len(fields)):  # small-loop(a state dict's fields: a few dozen)
        ref f = fields[i]
        if f.name.startswith("@"):
            continue
        if arrays and _moment_name(f.name):
            block.raw(f.data, f.dtype, _shape_of_field(f))
            block.name_last(f.name)
            continue
        var v = f64s(f)
        if f.rank == 0:
            keys.append(f.name.copy())
            numbers.append(v[0] if len(v) > 0 else 0.0)
        else:
            for k in range(len(v)):  # small-loop(a leaf's items: a few)
                keys.append(f.name + "." + String(k))
                numbers.append(v[k])
    return dict_value(keys, numbers, List[String]())


def opt_load_state_refusal(h: Int, fields: List[ResultArray]) raises -> String:
    """A training optimizer's load_state_dict(state_dict()) with the fields given: the refusal words, "" when it
    loaded (the moment arrays by name, the numeric leaves as the DICT `state`)."""
    var block = Block()
    var state = flat_dict(fields, True, block)
    var kw = Kw()
    kw.keys.append("state_dict")  # lane w655 (task O): torch's argument name (was `state`, the sequence ones' `sd`)
    kw.values.append(state^)
    var none = List[Float32]()
    try:
        _ = pc_call(h, String("load_state_dict"), none, 0, 0, 0, kw, block)
    except error:
        return String(error)
    return String("")


# ---------------------------------------------------------------------------------------------------------- JSON


comptime JSON_NULL = 0
comptime JSON_FALSE = 1
comptime JSON_TRUE = 2
comptime JSON_NUMBER = 3
comptime JSON_STRING = 4
comptime JSON_ARRAY = 5
comptime JSON_OBJECT = 6
comptime JSON_ABSENT = -1


struct JsonText(Movable):
    """A JSON text a method answered (BatchSource.state_dict, a stream's info, ImportedProgram.io): ONE object read once
    into its members' names, kinds and raw value texts (test side; nested values kept whole as their text)."""
    var root_kind: Int
    var names_: List[String]
    var kinds: List[Int]
    var raws: List[String]

    def __init__(out self, text: String) raises:
        self.names_ = List[String]()
        self.kinds = List[Int]()
        self.raws = List[String]()
        var b = text_bytes(text)
        var at = _ws(b, 0)
        self.root_kind = _kind_at(b, at)
        if self.root_kind != JSON_OBJECT:
            return
        at = _ws(b, at + 1)
        while at < len(b) and b[at] != UInt8(ord("}")):  # small-loop(the object's members: a handful)
            require(b[at] == UInt8(ord("\"")), "JSON: a member name must be a string")
            var name_end = _value_end(b, at)
            self.names_.append(_unquoted(b, at, name_end))
            at = _ws(b, name_end)
            require(at < len(b) and b[at] == UInt8(ord(":")), "JSON: a member name must be followed by ':'")
            at = _ws(b, at + 1)
            var end = _value_end(b, at)
            self.kinds.append(_kind_at(b, at))
            self.raws.append(_slice_text(b, at, end))
            at = _ws(b, end)
            if at < len(b) and b[at] == UInt8(ord(",")):
                at = _ws(b, at + 1)

    def _at(self, name: String) -> Int:
        for k in range(len(self.names_)):  # small-loop(the object's members)
            if self.names_[k] == name:
                return k
        return -1

    def has(self, name: String) -> Bool:
        return self._at(name) >= 0

    def names(self) -> List[String]:
        return self.names_.copy()

    def kind_of(self, name: String) -> Int:
        var k = self._at(name)
        return self.kinds[k] if k >= 0 else JSON_ABSENT

    def int_of(self, name: String) raises -> Int:
        var k = self._at(name)
        require(k >= 0 and self.kinds[k] == JSON_NUMBER, "the JSON has no number " + name)
        return Int(atof(self.raws[k]))

    def float_of(self, name: String) raises -> Float64:
        var k = self._at(name)
        require(k >= 0 and self.kinds[k] == JSON_NUMBER, "the JSON has no number " + name)
        return atof(self.raws[k])

    def ints_of(self, name: String) raises -> List[Int]:
        """An array member's integers."""
        var k = self._at(name)
        require(k >= 0 and self.kinds[k] == JSON_ARRAY, "the JSON has no array " + name)
        var b = text_bytes(self.raws[k])
        var dst = List[Int]()
        var at = _ws(b, 1)
        while at < len(b) and b[at] != UInt8(ord("]")):  # small-loop(a short array)
            var end = _value_end(b, at)
            require(_kind_at(b, at) == JSON_NUMBER, "the JSON array " + name + " holds a non-number")
            dst.append(Int(atof(_slice_text(b, at, end))))
            at = _ws(b, end)
            if at < len(b) and b[at] == UInt8(ord(",")):
                at = _ws(b, at + 1)
        return dst^

    def is_true(self, name: String) -> Bool:
        return self.kind_of(name) == JSON_TRUE


def _ws(b: List[UInt8], start: Int) -> Int:
    var at = start
    while at < len(b) and (b[at] == 32 or b[at] == 9 or b[at] == 10 or b[at] == 13):  # small-loop(white space)
        at += 1
    return at


def _kind_at(b: List[UInt8], at: Int) -> Int:
    if at >= len(b):
        return JSON_ABSENT
    var c = b[at]
    if c == UInt8(ord("{")):
        return JSON_OBJECT
    if c == UInt8(ord("[")):
        return JSON_ARRAY
    if c == UInt8(ord("\"")):
        return JSON_STRING
    if c == UInt8(ord("t")):
        return JSON_TRUE
    if c == UInt8(ord("f")):
        return JSON_FALSE
    if c == UInt8(ord("n")):
        return JSON_NULL
    return JSON_NUMBER


def _value_end(b: List[UInt8], start: Int) raises -> Int:
    """The index just past the value at `start` (a string with its escapes, a nested object or array whole, a word or
    a number up to its delimiter)."""
    require(start < len(b), "JSON: a value is missing")
    var c = b[start]
    if c == UInt8(ord("\"")):
        var at = start + 1
        while at < len(b) and b[at] != UInt8(ord("\"")):  # small-loop(one string's bytes)
            at += 2 if b[at] == UInt8(ord("\\")) else 1
        require(at < len(b), "JSON: an unterminated string")
        return at + 1
    if c == UInt8(ord("{")) or c == UInt8(ord("[")):
        var depth = 0
        var at = start
        while at < len(b):  # small-loop(one nested value's bytes)
            var d = b[at]
            if d == UInt8(ord("\"")):
                at = _value_end(b, at)
                continue
            if d == UInt8(ord("{")) or d == UInt8(ord("[")):
                depth += 1
            elif d == UInt8(ord("}")) or d == UInt8(ord("]")):
                depth -= 1
                if depth == 0:
                    return at + 1
            at += 1
        raise Error("JSON: an unterminated object or array")
    var at = start
    while at < len(b) and b[at] != UInt8(ord(",")) and b[at] != UInt8(ord("}")) and b[at] != UInt8(ord("]")) and (
            b[at] != 32 and b[at] != 9 and b[at] != 10 and b[at] != 13):  # small-loop(one word's bytes)
        at += 1
    return at


def _slice_text(b: List[UInt8], start: Int, end: Int) -> String:
    var part = List[UInt8](capacity=end - start)
    for i in range(start, end):  # small-loop(one value's bytes)
        part.append(b[i])
    return String(StringSlice(unsafe_from_utf8=Span(part)))


def _unquoted(b: List[UInt8], start: Int, end: Int) -> String:
    """A member name's text without its quotes (the names these checks read hold no escapes)."""
    return _slice_text(b, start + 1, end - 1)


# ---------------------------------------------------------------------------------------------------------- calls with inputs


def method_call(handle: Int, method: String, x: MemberMatrix, y: MemberMatrix, kw: Kw, mut block: Block,
                want_state: Bool) raises -> List[ResultArray]:
    """Method `method` with X / Y views of any dtype (a text's UTF-8 bytes, ids, ragged lengths), its keywords and
    its array block; with `want_state` its STATE output (the C entry's minted handle as the rank-0 int64 field
    "@state"), as parity_c_common.mojo `call_state` takes one."""
    return _block_call(handle, method, x, y, kw, block, want_state)


def state_of(fields: List[ResultArray]) raises -> Int:
    var at = field_at(fields, String("@state"))
    require(at >= 0, "the call made no state")
    return Int(_I64P(unsafe_from_address=Int(fields[at].data.unsafe_ptr()))[])


def view_of(data: List[UInt8], dtype: Int, rows: Int, cols: Int) -> MemberMatrix:
    """A MemberMatrix over `data` (the caller keeps it alive past the call; rows 0: not given)."""
    if rows == 0:
        return MemberMatrix()
    return MemberMatrix(Int(data.unsafe_ptr()), rows, cols, dtype)


def utf8_bytes(text: String) -> List[UInt8]:
    return text_bytes(text)


def i64_bytes(values: List[Int]) -> List[UInt8]:
    var b = List[UInt8](length=8 * max(len(values), 1), fill=UInt8(0))
    var p = _I64P(unsafe_from_address=Int(b.unsafe_ptr()))
    for i in range(len(values)):  # small-loop(a few ids)
        p[i] = Int64(values[i])
    return b^


def i32_words(data: List[UInt8]) -> List[Int]:
    var n = len(data) // 4
    var dst = List[Int](capacity=n)
    var p = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(data.unsafe_ptr()))
    for i in range(n):  # small-loop(a few ids)
        dst.append(Int(p[i]))
    _ = len(data)
    return dst^


def ids_block(values: List[Int], shape: List[Int]) -> Block:
    """An int32 ids array (a prompt) as a block."""
    var b = List[UInt8](length=4 * max(len(values), 1), fill=UInt8(0))
    var p = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(b.unsafe_ptr()))
    for i in range(len(values)):  # small-loop(a prompt's ids)
        p[i] = Int32(values[i])
    var block = Block()
    block.raw(b, MEMBER_I32, shape)
    return block^


def text_of(r: ResultArray) -> String:
    """A text field (TEXT, or UTF-8 bytes) as a String."""
    if r.dtype == RESULT_DTYPE_TEXT:
        var t = texts_of(r)
        return t[0].copy() if len(t) > 0 else String("")
    return String(StringSlice(unsafe_from_utf8=Span(r.data)))


def text_field(fields: List[ResultArray], name: String) raises -> String:
    var at = field_at(fields, name)
    require(at >= 0, "no field " + name)
    if fields[at].rank == 0 and len(fields[at].data) > 0 and fields[at].data[len(fields[at].data) - 1] == 0:
        # one TEXT value: its bytes before the NUL that ends it, a NUL inside kept (decode's text)
        var bytes = List[UInt8](capacity=len(fields[at].data))
        for i in range(len(fields[at].data) - 1):  # small-loop(one text's bytes)
            bytes.append(fields[at].data[i])
        return String(StringSlice(unsafe_from_utf8=Span(bytes)))
    return text_of(fields[at])


def attr_raw(handle: Int, name: String) raises -> List[UInt8]:
    """An attribute's stored bytes (a text attribute's NUL-ended UTF-8; mojolearn_estimator_attribute)."""
    var m = _adopt(handle)
    var dst = List[UInt8]()
    try:
        dst = m.attribute(name)
    finally:
        _give_back(m)
    return dst^


def attr_text(handle: Int, name: String) raises -> String:
    """A one-value TEXT attribute: its UTF-8 bytes up to the NUL that ends every stored TEXT value."""
    var b = attr_raw(handle, name)
    var n = 0
    while n < len(b) and b[n] != 0:  # small-loop(one text value's bytes)
        n += 1
    b.resize(n, UInt8(0))
    return String(StringSlice(unsafe_from_utf8=Span(b)))


def bytes_value(items: List[List[UInt8]]) -> SchemaValue:
    """A BYTES value (a list of byte strings: a vocabulary's tokens, flattened merge pairs): each item's bytes as a
    String (not necessarily UTF-8) and its exact length."""
    var v = SchemaValue(SCHEMA_VALUE_BYTES, 0.0, String(""))
    for i in range(len(items)):  # small-loop(a vocabulary's tokens: a few hundred)
        v.texts.append(String(StringSlice(unsafe_from_utf8=Span(items[i]))))
        v.exact.append(Int64(len(items[i])))
    return v^


def byte_tokens() -> List[List[UInt8]]:
    """[bytes([i]) for i in range(256)]."""
    var dst = List[List[UInt8]](capacity=256)
    for i in range(256):  # small-loop(256 single bytes)
        dst.append(List[UInt8](length=1, fill=UInt8(i)))
    return dst^


# ---------------------------------------------------------------------------------------------------------- LM fixtures


comptime LM_VOCAB = 260
comptime LM_D = 8
comptime LM_FF = 16
comptime LM_CONFIG = ('{"model_type": "llama", "hidden_size": 8, "num_attention_heads": 2, "num_key_value_heads": 2, '
                      '"intermediate_size": 16, "num_hidden_layers": 1, "vocab_size": 260, "rms_norm_eps": 1e-06, '
                      '"max_position_embeddings": 64, "tie_word_embeddings": false}')


def lm_write_model(directory: String, uniform: Bool) raises:
    """The tiny llama checkpoint of capi/tests/smoke_p3lm3.h `p3lm3_write_model` (hidden 8, two heads, one layer,
    vocabulary 260; a norm weight 1, every other weight ((k * 7 + t * 3) % 13 - 6) / 16, exact in float32), written
    as config.json and model.safetensors into `directory`. `uniform`: every non-norm weight 0, so every logit is 0
    and greedy picks id 0 (ties go to the lowest id)."""
    var names: List[String] = [
        "model.embed_tokens.weight", "model.norm.weight", "lm_head.weight",
        "model.layers.0.input_layernorm.weight", "model.layers.0.post_attention_layernorm.weight",
        "model.layers.0.self_attn.q_proj.weight", "model.layers.0.self_attn.k_proj.weight",
        "model.layers.0.self_attn.v_proj.weight", "model.layers.0.self_attn.o_proj.weight",
        "model.layers.0.mlp.gate_proj.weight", "model.layers.0.mlp.up_proj.weight",
        "model.layers.0.mlp.down_proj.weight"]
    var rows: List[Int] = [LM_VOCAB, 0, LM_VOCAB, 0, 0, LM_D, LM_D, LM_D, LM_D, LM_FF, LM_FF, LM_D]
    var cols: List[Int] = [LM_D, LM_D, LM_D, LM_D, LM_D, LM_D, LM_D, LM_D, LM_D, LM_D, LM_D, LM_FF]
    var header = String("{")
    var at = 0
    var data = List[UInt8]()
    for t in range(12):  # small-loop(12 tensors)
        var count = (rows[t] if rows[t] > 0 else 1) * cols[t]
        if t > 0:
            header += ","
        header += "\"" + names[t] + "\":{\"dtype\":\"F32\",\"shape\":["
        if rows[t] > 0:
            header += String(rows[t]) + "," + String(cols[t])
        else:
            header += String(cols[t])
        header += "],\"data_offsets\":[" + String(at) + "," + String(at + 4 * count) + "]}"
        at += 4 * count
        var values = List[Float32](capacity=count)
        for k in range(count):  # small-loop(a tiny tensor's weights: at most 2080)
            if rows[t] == 0:
                values.append(Float32(1.0))
            elif uniform:
                values.append(Float32(0.0))
            else:
                values.append(Float32((k * 7 + t * 3) % 13 - 6) / Float32(16.0))
        data.extend(bytes_of_f32(values))
    header += "}"
    var dst = List[UInt8](capacity=8 + header.byte_length() + len(data))
    var n = header.byte_length()
    for i in range(8):  # small-loop(the 8-byte little-endian header length)
        dst.append(UInt8((n >> (8 * i)) & 255))
    dst.extend(text_bytes(header))
    dst.extend(data^)
    write_bytes(directory + "/model.safetensors", dst)
    write_text(directory + "/config.json", String(LM_CONFIG))


def _spelling(b: Int) -> Int:
    """GPT-2's byte-to-unicode spelling of byte b."""
    if (b >= 33 and b <= 126) or (b >= 161 and b <= 172) or (b >= 174 and b <= 255):
        return b
    var n = 0
    for c in range(b):  # small-loop(the bytes below b)
        if not ((c >= 33 and c <= 126) or (c >= 161 and c <= 172) or (c >= 174 and c <= 255)):
            n += 1
    return 256 + n


comptime LM_BYTE_LEVEL_CUT = "{\"type\": \"ByteLevel\", \"use_regex\": true}"


def lm_write_tokenizer_json(directory: String, merges_json: String, vocab_extra: String, added_json: String,
                            normalizer_json: String,
                            pre_tokenizer_json: String, post_processor_json: String) raises:
    """A byte-level BPE tokenizer.json (capi/tests/smoke_p3lm3.h `p3lm3_write_tokenizer`): the 256 single bytes
    (id = byte) spelled as GPT-2 spells them, then `vocab_extra`, the merges JSON list, the added tokens JSON list,
    the normalizer JSON ('null' or '{"type": "NFC"}'), the pre_tokenizer JSON (`LM_BYTE_LEVEL_CUT`, or another) and
    the post_processor JSON ('null', or a template)."""
    var json = String("{\"normalizer\": ") + normalizer_json + ", \"pre_tokenizer\": " + pre_tokenizer_json
    json += ", \"decoder\": {\"type\": \"ByteLevel\"}, \"post_processor\": " + post_processor_json + ", "
    json += "\"added_tokens\": " + added_json + ", \"model\": {\"type\": \"BPE\", \"merges\": " + merges_json
    json += ", \"vocab\": {"
    for b in range(256):  # small-loop(256 byte spellings)
        if b > 0:
            json += ", "
        var s = chr(_spelling(b))
        json += "\""
        if s == "\"" or s == "\\":
            json += "\\"
        json += s + "\": " + String(b)
    json += vocab_extra + "}}}"
    write_text(directory + "/tokenizer.json", json)
