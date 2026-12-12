# SPDX-License-Identifier: Apache-2.0
"""The second helper module of the parity_c_* native checks (lane checks-c, 2026-12-09, second run): the four forms
the first run did not build, each written ONCE here and driven through the core the way the C library drives it.
No `main()` and no `test_*` here: a helper module, never a check file of its own. It builds on
checks/native_tests/parity_b_common.mojo and parity_c_common.mojo (imported, never edited from here).

  1. SESSIONS AND PROGRAMS. A Session (core/schema/nn_session.json, admission autograd/session_member.mojo
     `session_member_v2`) is made by name with `record` (an inference session runs programs: "programs run in an
     inference session (Session(record=False))", session_member.mojo:988); its tensors are the ids `tensor` / `ids`
     / `full` answer ("result"); an operation takes its tensors as ids by name. `capture(inputs=, outputs=)`,
     `load_program(path=)` are STATE OUTPUTS (C55: a Program state holding its session, minted by the one mint
     core/member_state_ops.mojo `member_state_outputs`, as core/verify_run.mojo mints it), here `prog_capture` /
     `prog_load`. A Program is driven as the conformance lane drives it ("on": "$p"): `run` with the inputs as its
     variadic array block (fields "output<k>", session_member.mojo:1574), `save(path, verify=)`, `inspect()` (a JSON
     text). A Program given to another operation (scan's cell, checkpoint's segment, custom_op's forward / backward)
     is an ESTIMATOR value with its nested description (parity_c_common.mojo `put_handle`).
  2. FUNCTIONS BY NAME. A schema function (core/schema/functions/*.json: import_model, BatchSource.seal ...) is run
     as core/verify_run.mojo `_function_state` runs it: core/function_route.mojo `function_find` once,
     `function_run` with the keywords, the RESULT's fields copied out and the RESULT released (`fn_fields`); a state
     output is the field's int64 handle (`fn_state`).
  3. FILE FIXTURES. A check writes its fixture files itself into a scratch directory of its own (TMPDIR, the process
     id, the check's word; `scratch_dir`) and removes them (`drop_dir`); nothing is committed as a binary. NumPy
     .npy files through the core's header writer (core/native_archive_npy_header.mojo `npy_header_v1`), the batch-
     shard directory of the streamed fits (autograd/batch_source.mojo FORMAT `mojolearn-batch-shards v1`, sealed by
     autograd/batch_source.mojo `batch_source_seal`), plain text files (a rank file, a vocabulary).
  4. OPTIMIZER ARRAYS. The training optimizers (core/schema/nn_optim.json: SGD, Adam, AdamW ...) hold the CALLER's
     float32 arrays: `bind_params` takes them as its variadic INOUT block (its `groups` the ParamGroup states), and
     `step` takes the held params then the gradients (training/optim_member.mojo `_held_params`), writing the new
     values into the caller's bytes in place. `OptArrays` keeps those bytes alive across calls (part 6) and reads
     them back.

Every helper names its input lists again after the call that read them through an address (AGENTS.md part 6).
Serial by nature: one state is used from one thread; each helper is one call.
"""
from std.os import getenv, mkdir, rmdir, remove, listdir
from std.os.path import isdir
from std.ffi import c_int, external_call
from checks.native_tests.testsuite_cases import require
from checks.native_tests.parity_b_common import Kw, pb_new, pb_free, f64s, texts_of
from checks.native_tests.parity_c_common import (
    Block, pc_call, call0, call0_refusal, call_state, field_at, put_ints, put_handle, put_handles, kw_int, kw_text,
    kw_bool, int_tuple, container_ints,
)
from core.result_store import ResultArray, result_at, result_release
from core.function_route import function_find, function_run, function_plan_at, function_sizes
from core.function_call import FunctionView, FUNCTION_SIZE_WORDS, FUNCTION_OUTPUT_SCALAR
from core.native_archive_npy_header import npy_header_v1
from core.member_abi import MEMBER_F32, MEMBER_F64, MEMBER_I64
from autograd.batch_source import batch_source_seal
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_DICT, SCHEMA_VALUE_BYTES
from core.native_json_value import (
    JsonDoc, json_parse, json_member, json_kind, json_number_int, json_count, json_item, JSON_OBJECT, JSON_NUMBER,
    JSON_ARRAY, JSON_TRUE,
)
from core.member_abi import MemberCall, MemberMatrix, MEMBER_I32, MEMBER_FAMILY_QUERY
from core.member_schema_cache import schema_estimator_ref
from core.member_schema_run import (
    schema_method_find, schema_attribute_find, schema_attribute_read, schema_attribute_copy,
)
from core.member_state_ops import member_state_outputs
from core.member_state_table import member_state_find
from core.member_host_door import member_host_call_result, member_host_call
from core.result_store import RESULT_DTYPE_TEXT

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]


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


def t32(s: Int, values: List[Float32], shape: List[Int]) raises -> Int:
    """Session.tensor(values) (requires_grad False)."""
    var block = Block()
    block.f32(values, shape)
    var none = List[Float32]()
    return first_int(pc_call(s, String("tensor"), none, 0, 0, 0, Kw(), block))


def t32g(s: Int, values: List[Float32], shape: List[Int]) raises -> Int:
    """Session.tensor(values, requires_grad=True)."""
    var block = Block()
    block.f32(values, shape)
    var none = List[Float32]()
    return first_int(pc_call(s, String("tensor"), none, 0, 0, 0, kw_bool("requires_grad", True), block))


def t_ids(s: Int, values: List[Int], shape: List[Int]) raises -> Int:
    """Session.ids(values) (int64)."""
    var block = Block()
    block.i64(values, shape)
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
    var k = kw_int("a", a)
    k.put_int("b", b)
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
    return op(s, "sum", kx("x", h))


def t_scale(s: Int, h: Int, factor: Float64) raises -> Int:
    var k = kx("x", h)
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
    """Output k's bytes ("outputs.<k>": lane core12, the per-output LIST the core answers; was "output<k>")."""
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
    """Schema function `name` run by name with `kw` and the arrays of `block` under `array_keys` (a list array: its
    key once per item), as core/verify_run.mojo `_call_function` runs one: the arrays as ranked views, the visible
    SCALAR outputs as rank-0 float64 fields, then the RESULT's fields copied out and the RESULT released. An array
    the function writes in place (clip_grad_norm_'s grads) is read back from `block.bytes`."""
    var id = function_find(name)
    require(id >= 0, "no function named " + name + " in the core schema")
    var views = List[FunctionView](capacity=block.count())
    for j in range(block.count()):  # small-loop(the call's arrays: a few)
        views.append(FunctionView.ranked(Int(block.bytes[j].unsafe_ptr()), Int(block.ranks[j]),
                                         Int(block.dims[j].unsafe_ptr()) if len(block.dims[j]) > 0 else 0,
                                         Int(block.dtypes[j])))
    var plan = function_plan_at(id)
    var n_scalars = len(plan[].scalars)
    var scalars = List[Float64](length=n_scalars if n_scalars > 0 else 1, fill=0.0)
    var sizes = function_sizes(id, kw.keys, kw.values, array_keys, views)
    var handle = function_run(id, kw.keys, kw.values, array_keys, views, List[FunctionView](),
                              Int(scalars.unsafe_ptr()), n_scalars)
    block.keep()
    var out = List[ResultArray]()
    try:
        var s = 0
        var scalars_in_values = not plan[].layout.result_object
        for k in range(len(plan[].visible) if scalars_in_values else 0):  # small-loop(the visible outputs)
            ref o = plan[].layout.outputs[plan[].visible[k]]
            if o.kind != FUNCTION_OUTPUT_SCALAR:
                continue
            if sizes[FUNCTION_SIZE_WORDS * k + 1] >= 0 and s < len(scalars):
                var word = List[UInt8](length=8, fill=UInt8(0))
                MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(word.unsafe_ptr()))[] = scalars[s]
                out.append(ResultArray(o.name.copy(), MEMBER_F64, 0, 1, 0, word^))
            s += 1
        if handle != 0:
            var kept = result_at(handle)
            for f in range(len(kept[].arrays)):  # small-loop(the RESULT's fields: a handful)
                out.append(kept[].arrays[f].copy())
    except error:
        result_release(handle)
        raise error^
    result_release(handle)
    _ = len(scalars)
    _ = len(views)
    return out^


def fn_fields(name: String, kw: Kw) raises -> List[ResultArray]:
    """Schema function `name` run by name with `kw` and no arrays (`fn_call`)."""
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
    """A function whose output `field` is a STATE (import_model's program): its handle (the field's last int64)."""
    var fields = fn_fields(name, kw)
    var at = field_at(fields, field)
    require(at >= 0 and len(fields[at].data) >= 8, name + " answered no state " + field)
    var p = _I64P(unsafe_from_address=Int(fields[at].data.unsafe_ptr()))
    var handle = Int(p[len(fields[at].data) // 8 - 1])
    _ = len(fields)
    require(handle != 0, name + " answered state 0")
    return handle


# ---------------------------------------------------------------------------------------------------------- files


def scratch_dir(word: String) raises -> String:
    """A scratch directory of this process for check `word` (TMPDIR, the pid, the word), made when absent; the
    check removes it with `drop_dir`."""
    var raw = getenv("TMPDIR", "/tmp")
    var end = raw.byte_length()
    var raw_bytes = raw.as_bytes()
    while end > 1 and raw_bytes[end - 1] == UInt8(ord("/")):  # small-loop(trailing slashes of one path)
        end -= 1
    var base = String(raw[byte=0:end])
    var directory = base + "/mojolearn-parity-c2-" + String(Int(external_call["getpid", c_int]())) + "-" + word
    if not isdir(directory):
        mkdir(directory, 0o700)
    return directory^


def drop_dir(directory: String):
    """Remove a scratch directory's files, then the directory (a refusal is dropped: cleanup never hides the check's
    own error). One level: the fixtures write no subdirectories."""
    try:
        var names = listdir(directory)
        for i in range(len(names)):  # small-loop(a fixture's files: a handful)
            try:
                remove(directory + "/" + names[i])
            except:
                pass
        rmdir(directory)
    except:
        pass


def write_bytes(path: String, data: List[UInt8]) raises:
    with open(path, "w") as fh:
        fh.write_bytes(Span(data))


def write_text(path: String, text: String) raises:
    var b = List[UInt8](capacity=text.byte_length())
    for c in text.as_bytes():  # small-loop(a fixture file's bytes: at most a few kilobytes)
        b.append(c)
    write_bytes(path, b)


def read_bytes(path: String) raises -> List[UInt8]:
    with open(path, "r") as fh:
        return fh.read_bytes()


def npy_f32(shape: List[Int], values: List[Float32]) raises -> List[UInt8]:
    """A float32 .npy file's bytes (version 1 header, C order)."""
    var out = npy_header_v1(String("<f4"), False, shape)
    var at = len(out)
    out.resize(at + 4 * len(values), UInt8(0))
    var words = _F32P(unsafe_from_address=Int(out.unsafe_ptr()) + at)
    for k in range(len(values)):  # small-loop(a fixture's values: tens)
        words[k] = values[k]
    return out^


def npy_i64(shape: List[Int], values: List[Int64]) raises -> List[UInt8]:
    """An int64 .npy file's bytes."""
    var out = npy_header_v1(String("<i8"), False, shape)
    var at = len(out)
    out.resize(at + 8 * len(values), UInt8(0))
    var words = _I64P(unsafe_from_address=Int(out.unsafe_ptr()) + at)
    for k in range(len(values)):  # small-loop(a fixture's values: a handful)
        words[k] = values[k]
    return out^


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


def shards_write(root: String, targets: String, width: Int, seal: Bool, scale: Float32) raises -> String:
    """test_stream_fits_boundary `_shards`: two shards of 7 records (lengths 1 to 4, F = 2) with a target row each:
    "dense" (width floats, (i % 5) / 5), "classes" (one class index (i + k) % 3) or "steps" (width floats a step,
    padded to the longest record); steps element i of shard k = scale * (i % 7 - 3) / 4 + k. Sealed when `seal`
    (autograd/batch_source.mojo `batch_source_seal`, the old `BatchSource.seal(root) == 2`). Its directory."""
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
    seed=5, bucket_batches=2) (the caller appends or overrides nothing: a check that needs another keyword builds its
    own Kw)."""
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


# A small ONNX model writer (the old tests/custom_models/_onnx_fixture.py, archive python-tests-disaster-20261209):
# the protobuf wire format for the fields the importer reads (field numbers of onnx/onnx.proto3). A check writes its
# model file itself into its scratch directory; nothing is committed as a binary.
comptime ONNX_F32 = 1
comptime ONNX_I64 = 7
comptime ONNX_BOOL = 9


def pb_varint_put(mut out: List[UInt8], v: Int):
    var u = UInt64(v)
    while u >= UInt64(0x80):  # small-loop(a varint's bytes: at most ten)
        out.append(UInt8(Int(u & UInt64(0x7F))) | UInt8(0x80))
        u = u >> 7
    out.append(UInt8(Int(u)))


def pb_key(mut out: List[UInt8], num: Int, wire: Int):
    pb_varint_put(out, num * 8 + wire)


def pb_int(mut out: List[UInt8], num: Int, v: Int):
    pb_key(out, num, 0)
    pb_varint_put(out, v)


def pb_bytes(mut out: List[UInt8], num: Int, b: List[UInt8]):
    pb_key(out, num, 2)
    pb_varint_put(out, len(b))
    for i in range(len(b)):  # small-loop(a message's bytes: a fixture's few hundred)
        out.append(b[i])


def pb_str(mut out: List[UInt8], num: Int, s: String):
    var b = List[UInt8](capacity=s.byte_length())
    for c in s.as_bytes():  # small-loop(a name's bytes)
        b.append(c)
    pb_bytes(out, num, b)


def pb_float(mut out: List[UInt8], num: Int, x: Float32):
    pb_key(out, num, 5)
    var b = bytes_of_f32(List[Float32](length=1, fill=x))
    for i in range(4):  # small-loop(4 bytes)
        out.append(b[i])


def pb_packed(mut out: List[UInt8], num: Int, values: List[Int]):
    var inner = List[UInt8]()
    for i in range(len(values)):  # small-loop(a few ints)
        pb_varint_put(inner, values[i])
    pb_bytes(out, num, inner)


def onnx_tensor(name: String, dtype: Int, shape: List[Int], raw: List[UInt8]) -> List[UInt8]:
    """TensorProto: dims (1, packed), data_type (2), name (8), raw_data (9)."""
    var out = List[UInt8]()
    if len(shape) > 0:
        pb_packed(out, 1, shape)
    pb_int(out, 2, dtype)
    pb_str(out, 8, name)
    pb_bytes(out, 9, raw)
    return out^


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
    var out = List[UInt8]()
    pb_str(out, 1, name)
    pb_bytes(out, 2, ty)
    return out^


def onnx_attr_int(name: String, v: Int) -> List[UInt8]:
    """AttributeProto INT: name (1), type (20) = 2, i (3)."""
    var out = List[UInt8]()
    pb_str(out, 1, name)
    pb_int(out, 20, 2)
    pb_int(out, 3, v)
    return out^


def onnx_attr_ints(name: String, values: List[Int]) -> List[UInt8]:
    """AttributeProto INTS: type 7, ints (8, packed)."""
    var out = List[UInt8]()
    pb_str(out, 1, name)
    pb_int(out, 20, 7)
    pb_packed(out, 8, values)
    return out^


def onnx_attr_str(name: String, v: String) -> List[UInt8]:
    """AttributeProto STRING: type 3, s (4)."""
    var out = List[UInt8]()
    pb_str(out, 1, name)
    pb_int(out, 20, 3)
    pb_str(out, 4, v)
    return out^


def onnx_node(op_type: String, inputs: List[String], outputs: List[String], name: String,
              attrs: List[List[UInt8]]) -> List[UInt8]:
    """NodeProto: input (1), output (2), name (3), op_type (4), attribute (5)."""
    var out = List[UInt8]()
    for i in range(len(inputs)):  # small-loop(a node's inputs)
        pb_str(out, 1, inputs[i])
    for i in range(len(outputs)):  # small-loop(a node's outputs)
        pb_str(out, 2, outputs[i])
    if name.byte_length() > 0:
        pb_str(out, 3, name)
    pb_str(out, 4, op_type)
    for i in range(len(attrs)):  # small-loop(a node's attributes)
        pb_bytes(out, 5, attrs[i])
    return out^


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
    """importers.import_model(path) (core/schema/functions/nn_import_top.json): the ImportedProgram state."""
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
    var none = List[Float32]()
    var fields = pc_call(h, String("step"), none, 0, 0, 0, kw, block)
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
    """nn.ParamGroup(**kw) (a param_groups dict, lifted: core/schema/nn_optim.json ParamGroup)."""
    return pb_new(String("ParamGroup"), kw)


def group_params(count: Int) -> Kw:
    """A group dict {'params': <its `count` arrays>} for a training optimizer: the arrays ride in the block in group
    order and the group names how many (training/param_group_spec.mojo `param_group_read`: `count` = the ids)."""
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
    texts, parallel (training/schedule_schema.mojo reads `texts[k]` for 'kind'; an empty `texts`: numbers only)."""
    var v = SchemaValue(SCHEMA_VALUE_DICT, numbers.copy(), 0, keys.copy())
    v.texts = texts.copy()
    return v^


def _moment_name(name: String) -> Bool:
    """A training optimizer state_dict's array leaves (training/optim_member.mojo `_load_torch` finds them by name)."""
    return (name.endswith("exp_avg") or name.endswith("exp_avg_sq") or name.endswith("buf_initialized")
            or name.endswith("max_exp_avg_sq"))


def flat_dict(fields: List[ResultArray], arrays: Bool, mut block: Block) -> SchemaValue:
    """A state_dict's fields handed back as Python's flattened dict (python_dict_flatten: a list's items numbered
    '<key>.<k>'): every numeric leaf into the DICT; with `arrays`, the moment arrays (`_moment_name`) into `block`
    by name instead (a training optimizer's load_state_dict). The reserved '@' fields are left out."""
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


def _shape_of_field(r: ResultArray) -> List[Int]:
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


def opt_load_state_refusal(h: Int, fields: List[ResultArray]) raises -> String:
    """A training optimizer's load_state_dict(state_dict()) with the fields given: the refusal words, "" when it
    loaded (the moment arrays by name, the numeric leaves as the DICT `state`)."""
    var block = Block()
    var state = flat_dict(fields, True, block)
    var kw = Kw()
    kw.keys.append("state")
    kw.values.append(state^)
    var none = List[Float32]()
    try:
        _ = pc_call(h, String("load_state_dict"), none, 0, 0, 0, kw, block)
    except error:
        return String(error)
    return String("")


struct JsonText(Movable):
    """A JSON text a method answered (optimizer_state, BatchSource.state_dict, ImportedProgram.io), parsed once by
    the core's reader (core/native_json_value.mojo)."""
    var doc: JsonDoc
    var root: Int

    def __init__(out self, text: String) raises:
        self.doc = JsonDoc()
        var raw = List[UInt8](capacity=text.byte_length())
        for c in text.as_bytes():  # small-loop(a short report's bytes)
            raw.append(c)
        self.root = json_parse(self.doc, raw)

    def has(self, name: String) -> Bool:
        return json_member(self.doc, self.root, name) >= 0

    def names(self) -> List[String]:
        if self.root < 0 or json_kind(self.doc, self.root) != JSON_OBJECT:
            return List[String]()
        return self.doc.names[self.root].copy()

    def int_of(self, name: String) raises -> Int:
        var node = json_member(self.doc, self.root, name)
        require(node >= 0, "the JSON has no " + name)
        return json_number_int(self.doc, node)

    def float_of(self, name: String) raises -> Float64:
        var node = json_member(self.doc, self.root, name)
        require(node >= 0 and json_kind(self.doc, node) == JSON_NUMBER, "the JSON has no number " + name)
        return atof(self.doc.text[node])

    def kind_of(self, name: String) -> Int:
        return json_kind(self.doc, json_member(self.doc, self.root, name))

    def ints_of(self, name: String) raises -> List[Int]:
        """An array member's integers."""
        var node = json_member(self.doc, self.root, name)
        require(node >= 0 and json_kind(self.doc, node) == JSON_ARRAY, "the JSON has no array " + name)
        var out = List[Int]()
        for i in range(json_count(self.doc, node)):  # small-loop(a short array)
            out.append(json_number_int(self.doc, json_item(self.doc, node, i)))
        return out^

    def is_true(self, name: String) -> Bool:
        return self.kind_of(name) == JSON_TRUE


# ---------------------------------------------------------------------------------------------------------- calls with inputs


def method_call(handle: Int, method: String, x: MemberMatrix, y: MemberMatrix, kw: Kw, mut block: Block,
                want_state: Bool) raises -> List[ResultArray]:
    """Method `method` with X / Y views of any dtype (a text's UTF-8 bytes, ids, ragged lengths), its keywords and
    its array block; with `want_state` its STATE output minted (the first made handle as a rank-0 int64 field
    "@state", the other made states freed), as parity_c_common.mojo `call_state` mints one."""
    var entry = member_state_find(handle)
    ref e = schema_estimator_ref(entry[].record.index)[]
    var which = schema_method_find(e, method)
    require(which >= 0, e.name + " has no method " + method + " in the core schema")
    var call = MemberCall(entry[].plan.route, entry[].state)
    call.x = x
    call.y = y
    call.weights = MemberMatrix()
    call.flags = 0
    if e.methods[which].query >= 0:
        call.flags = MEMBER_FAMILY_QUERY
        call.block = e.methods[which].query
    if block.count() > 0:
        block.seal(call)
    var kept = List[ResultArray]()
    if want_state:
        member_host_call(entry[].plan, entry[].record, e.methods[which].op, call, kw.keys, kw.values, MemberMatrix(),
                         kept)
        var made = member_state_outputs(entry, handle, e.methods[which], call, kw.keys, kw.values, 0, 0, kept)
        block.keep()
        require(len(made) > 0, e.name + "." + method + " made no state")
        for i in range(1, len(made)):  # small-loop(the states one call made: one)
            pb_free(made[i])
        var word = List[UInt8](length=8, fill=UInt8(0))
        _I64P(unsafe_from_address=Int(word.unsafe_ptr()))[] = Int64(made[0])
        kept.append(ResultArray(String("@state"), MEMBER_I64, 0, 1, 0, word^))
        return kept^
    member_host_call_result(entry[].plan, entry[].record, e.methods[which].op, call, kw.keys, kw.values, kept)
    block.keep()
    return kept^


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
    var b = List[UInt8](capacity=text.byte_length())
    for c in text.as_bytes():  # small-loop(a short text's bytes)
        b.append(c)
    return b^


def i64_bytes(values: List[Int]) -> List[UInt8]:
    var b = List[UInt8](length=8 * max(len(values), 1), fill=UInt8(0))
    var p = _I64P(unsafe_from_address=Int(b.unsafe_ptr()))
    for i in range(len(values)):  # small-loop(a few ids)
        p[i] = Int64(values[i])
    return b^


def i32_words(data: List[UInt8]) -> List[Int]:
    var n = len(data) // 4
    var out = List[Int](capacity=n)
    var p = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(data.unsafe_ptr()))
    for i in range(n):  # small-loop(a few ids)
        out.append(Int(p[i]))
    _ = len(data)
    return out^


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
    return text_of(fields[at])


def attr_raw(handle: Int, name: String) raises -> List[UInt8]:
    """An attribute's stored bytes (a text attribute's UTF-8)."""
    var entry = member_state_find(handle)
    ref e = schema_estimator_ref(entry[].record.index)[]
    var which = schema_attribute_find(e, name)
    require(which >= 0, e.name + " has no attribute " + name + " in the core schema")
    var attr = schema_attribute_read(entry[].plan, entry[].record, entry[].state, e, which)
    var nbytes = attr.bytes()
    var buffer = List[UInt8](length=max(nbytes, 1), fill=UInt8(0))
    if nbytes > 0:
        schema_attribute_copy(attr, Int(buffer.unsafe_ptr()), nbytes, -1)
    buffer.resize(nbytes, UInt8(0))
    return buffer^


def attr_text(handle: Int, name: String) raises -> String:
    """A one-value TEXT attribute: its UTF-8 bytes up to the NUL that ends every stored TEXT value
    (core/member_schema_run.mojo: "the one form of every TEXT read"; the NUL was kept in the String before)."""
    var b = attr_raw(handle, name)
    var n = 0
    while n < len(b) and b[n] != 0:  # small-loop(one text value's bytes)
        n += 1
    b.resize(n, UInt8(0))
    return String(StringSlice(unsafe_from_utf8=Span(b)))


def bytes_value(items: List[List[UInt8]]) -> SchemaValue:
    """A BYTES value (a list of byte strings: a vocabulary's tokens, flattened merge pairs): each item's bytes as a
    String (not necessarily UTF-8) and its exact length (transformer/causal_member.mojo reads `texts[k]` bytes up to
    `exact[k]`)."""
    var v = SchemaValue(SCHEMA_VALUE_BYTES, 0.0, String(""))
    for i in range(len(items)):  # small-loop(a vocabulary's tokens: a few hundred)
        v.texts.append(String(StringSlice(unsafe_from_utf8=Span(items[i]))))
        v.exact.append(Int64(len(items[i])))
    return v^


def byte_tokens() -> List[List[UInt8]]:
    """[bytes([i]) for i in range(256)]."""
    var out = List[List[UInt8]](capacity=256)
    for i in range(256):  # small-loop(256 single bytes)
        out.append(List[UInt8](length=1, fill=UInt8(i)))
    return out^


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
    and greedy picks id 0 (the old tests' `load_fixture(uniform=True)`: ties go to the lowest id)."""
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
        var b = bytes_of_f32(values)
        for i in range(len(b)):  # small-loop(a tensor's bytes)
            data.append(b[i])
    header += "}"
    var out = List[UInt8](capacity=8 + header.byte_length() + len(data))
    var n = header.byte_length()
    for i in range(8):  # small-loop(the 8-byte little-endian header length)
        out.append(UInt8((n >> (8 * i)) & 255))
    for c in header.as_bytes():  # small-loop(the header's bytes)
        out.append(c)
    for i in range(len(data)):  # small-loop(the weights' bytes)
        out.append(data[i])
    write_bytes(directory + "/model.safetensors", out)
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


def lm_write_tokenizer_json(directory: String, merges_json: String, vocab_extra: String, added_json: String,
                            normalizer_json: String) raises:
    """A byte-level BPE tokenizer.json (capi/tests/smoke_p3lm3.h `p3lm3_write_tokenizer`): the 256 single bytes
    (id = byte) spelled as GPT-2 spells them, then `vocab_extra` (', "he": 256' ...), the merges JSON list, the
    added tokens JSON list and the normalizer JSON ('null' or '{"type": "NFC"}')."""
    var json = String("{\"normalizer\": ") + normalizer_json + ", \"pre_tokenizer\": {\"type\": \"ByteLevel\", "
    json += "\"use_regex\": true}, \"decoder\": {\"type\": \"ByteLevel\"}, \"post_processor\": null, "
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
