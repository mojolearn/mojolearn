# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
"""Programs, sessions, imports and streamed training at the public boundary (lane checks-a run 4, 2026-12-09; suite
module, no `main`: checks/native_tests/parity_a_public_check.mojo ran it; a linked check of its own since lane parity-link). Old tests (python_capi/tests/ on
origin/archive/python-tests-disaster-20261209): test_parity_program_decode.py, test_parity_models.py,
test_parity_byte_lm_session.py, test_parity_nativerecords.py, test_parity_autograd.py, test_parity_batch_source.py.
Every call is the core's typed admission of a Session / Program / BatchSource / Sequential state
(core/schema/nn_session.json, nn_sequential.json), made through parity_a_graphs.mojo (`s_*`, `p_call`) and the typed
wrappers; model files, shard directories and checkpoints are written by the check into a scratch directory it removes.
Expected values are the old tests' literals (the token walk (t + 1) mod vocab, relu(a * a) by hand, the refusal
words) or equalities of two runs.

    0  oR352 decode of a next-token graph records every step: 10 iterations, int32 tokens (10, 2) = the walk, for
       unroll 1, 2, 3, 8; the output is int32
    1  oR353 decode n=0: 0 iterations, no token rows
    2  oR354 while_loop carries int32 state: 3 iterations, the output 3, check_every 1 and 4
    3  oR355 Session.state(ids=True) holds 4; a decode with state=[pos] resets it to 0
    4  oR356 decode with a state handle that is not a state tensor is refused
    5  oR519 Program.run_dynamic: relu(a * a) = [[4, 1, 0], [1, 4, 9]] plain, optimize=True and profile=True (the
       profile names mojolearn-execution-profile/1); a rank-9 input with profile refused naming rank
    6  oR55 a Program captured from a Session(device='cpu') runs twice to the same bytes on it
    7  oR57 / oR58 / oR59 import_model: device='tpu' refused in the shared device words; no device runs (4, 3);
       this column's device runs to the default's bytes; device='cpu' is served on every column (decided item 8)
    8  oR557 import_model(path) and import_model(importers.onnx.read(path)) give the same input / output description
       and the same output bytes
    9  oR5 Sequential checkpoints: a flipped byte and a truncated file are refused naming CKPT_REFUSE; a resume under
       another optimizer is refused naming resume
   10  oR6 Program.distribute: devices (0, 0) refused naming duplicate, logical_shards=0 naming logical_shards; a fit of
       2 target rows for 3 input rows refused naming sample count; a damaged distributed checkpoint is refused
   11  oR10 Program.fit(source=): arrays refused ("takes no arrays"), steps without a source ("steps applies to a
       source"), tol, batch_size=64 ("omit batch_size or open the source with batch_size=64"), shuffle, seed refused;
       nothing consumed; the source's own batch_size with steps=1 consumes one batch
   12  oR12 a training checkpoint carries centered RMSprop: the resumed step equals the uninterrupted one, word for word
   13  oR13 BatchSource.load_state_dict refuses another seed ("not the one") and other format words
   14  oR14 a program reshaped to the captured length (8, F) is refused on a batch of another length
   15  oR16 save_training of an unsealed source is refused ("records no content digest", "BatchSource.seal"), and so
       is its load_state_dict
   16  oR17 same-shaped replacement shards are refused by load_training ("not the data the checkpoint was saved
       with") and load_state_dict ("not the data"), nothing consumed; the original shards load (consumed 1)
   17  oR18 a changed field mapping (steps, mask) / (lengths, steps) is refused naming "are not the fields"
   18  oR19 a second save replaces the checkpoint: a hard link to the first keeps its bytes, the directory holds no
       temporary, both load (consumed 1, then 2)
   19  Program.run_if(condition, otherwise): sum(x) 6 runs the body x * x = [1, 4, 9], sum 0 runs otherwise x + x =
       [2, -2, 0], the same with optimize=True; no otherwise refused (2026-12-16: no call of it succeeded before)
   20  Session.mesh_block: weights chosen so the answer is derived by hand (the note above `_mesh_block`): the default
       swish, activation='relu' and eps=0.5 each give their derived (3, 2) answer, which depends on the mesh-to-grid
       edges into each grid node; gnn_msg_steps=2 for one step's weights refused (2026-12-16: no call of it succeeded)
"""
from std.math import exp, sqrt
from std.ffi import c_int, external_call
from std.os import listdir, mkdir
from std.os.path import isdir
from std.testing import TestSuite
from checks.native_tests.testsuite_base import check_cases_serial, require
from native.parity_a_public import (
    has, expect_words, one_key, one_value, made, call, same_bytes, same_f32, NdArg, nd_f32, nd_i64, nd_absent,
    admit_core, fields_bytes, same_byte_lists, field_shape, shape_is, ints2, ints3, pseudo, adopt_output,
    linked_device_word,
)
from mojo_api.functions import FunctionArray
from native.parity_a_files import scratch_dir, drop_dir, write_bytes, write_text, read_bytes, npy_f32, npy_i64
from native.parity_a_graphs import (
    s_call, s_tensor, s_ids, s_state, s_op, s_two, s_one, s_reshape, s_numpy, s_capture, s_optimizer, p_call,
    p_refusal, first_field, json_int, OnnxTensor, t_f32, value_info, node, no_attrs, names1, names2, write_model,
    ONNX_F32,
)
from mojo_api.member import (
    Member, NamedOutputs, named_int, named_float, named_bool, named_text, named_tensors, named_integers, named_texts,
    Value,
)
from mojo_api.estimators_generated import Session, Program, ImportedProgram, BatchSource, Sequential, DistributedProgram
from mojo_api.values import MemberMatrix, SchemaValue
from mojo_api.capi_extern import MEMBER_F32, MEMBER_I32, MEMBER_I64, MEMBER_OP_PREDICT, MEMBER_OP_TRANSFORM

comptime PARITY_PROGRAM_CASES = 21
comptime F = 2


def _refused_with(problem: String, word: String, what: String) raises:
    expect_words(problem, word, what)


# ---- the next-token graph (decode / while_loop)


def _table(vocab: Int) -> List[Float32]:
    """(vocab, vocab): row t has its maximum at (t + 1) % vocab, so embedding + argmax walks the tokens."""
    var t = List[Float32](length=vocab * vocab, fill=0.0)
    for r in range(vocab):  # small-loop(table rows)
        t[r * vocab + (r + 1) % vocab] = 1.0
    return t^


def _argmax(mut s: Session, logits: Int) raises -> Int:
    var keys: List[String] = ["input", "dim", "keepdim", "int32"]  # lane w642: torch's names
    var values = List[SchemaValue]()
    values.append(named_int(logits))
    values.append(named_int(-1))
    values.append(named_bool(True))
    values.append(named_bool(True))
    return s_op(s.member, 113, keys, values)


def _next_token(mut s: Session, vocab: Int, first: List[Int64], rows: Int, mut ids: Int) raises -> Int:
    """argmax(embedding(ids, table), axis=-1, keepdims, int32): the output handle; `ids` the input handle (lane w642:
    embedding takes torch's (input, weight))."""
    var table = s_tensor(s.member, _table(vocab), ints2(vocab, vocab))
    ids = s_ids(s.member, first, ints2(rows, 1))
    var keys: List[String] = ["input_tensor", "weight"]
    var values = List[SchemaValue]()
    values.append(named_int(ids))
    values.append(named_int(table))
    var arrays = List[NdArg]()
    arrays.append(nd_absent())
    var logits = s_call(s.member, 96, keys, values, arrays)
    return _argmax(s, logits)


def _step_program(mut s: Session, vocab: Int, first: List[Int64], rows: Int) raises -> Program:
    var ids = 0
    var nxt = _next_token(s, vocab, first, rows, ids)
    var ins: List[Int] = [ids]
    var outs: List[Int] = [nxt]
    return s_capture(s, ins, outs)


def _decode(mut p: Program, arrays: List[NdArg], n: Int, unroll: Int, state: List[Int64],
            mut iterations: Int) raises -> NamedOutputs:
    var keys = one_key(String("n"))
    var values = List[SchemaValue]()
    values.append(named_int(n))
    if unroll > 0:
        keys.append(String("unroll"))
        values.append(named_int(unroll))
    if len(state) > 0:
        keys.append(String("state"))
        values.append(named_tensors(state))
    var words = List[Int64]()
    var flags: List[Bool] = [False, False, True]
    var r = p_call(p.member, 2008, keys, values, arrays, flags, words)
    iterations = Int(words[2])
    return r^


def _decode_steps() raises:
    var vocab = 7
    var first: List[Int64] = [2, 5]
    var unrolls: List[Int] = [1, 2, 3, 8]
    for u in range(4):  # small-loop(unroll settings)
        var s = Session()
        var step = _step_program(s, vocab, first, 2)
        var arrays = List[NdArg]()
        arrays.append(nd_i64(first, ints2(2, 1)))
        var iterations = 0
        var r = _decode(step, arrays, 10, unrolls[u], List[Int64](), iterations)
        require(iterations == 10, "decode ran " + String(iterations) + " steps, not 10")
        var k = r.index(String("tokens"))
        require(k >= 0 and r.dtype_of(String("tokens")) == MEMBER_I32, "decode's tokens are not int32")
        require(shape_is(field_shape(r, String("tokens")), ints2(10, 2)), "decode's tokens are not (10, 2)")
        var tokens = r.ints(String("tokens"))
        var cur: List[Int] = [2, 5]
        for t in range(10):  # small-loop(steps)
            for b in range(2):  # small-loop(rows)
                cur[b] = (cur[b] + 1) % vocab
                require(tokens[t * 2 + b] == cur[b], "unroll " + String(unrolls[u]) + ": the step " + String(t)
                        + " token is not the walk")
        var o = first_field(r, String("outputs"))
        require(o >= 0 and r.dtype_of(r.name_at(o)) == MEMBER_I32, "decode's output is not int32")
        _ = len(first)


def _decode_zero() raises:
    var s = Session()
    var one: List[Int64] = [1]
    var step = _step_program(s, 4, one, 1)
    var arrays = List[NdArg]()
    arrays.append(nd_i64(one, ints2(1, 1)))
    var iterations = -1
    var r = _decode(step, arrays, 0, 0, List[Int64](), iterations)
    require(iterations == 0, "decode(n=0) ran " + String(iterations) + " steps")
    require(len(r.ints(String("tokens"))) == 0, "decode(n=0) recorded tokens")
    _ = len(one)


def _while_loop() raises:
    var everies: List[Int] = [1, 4]
    for e in range(2):  # small-loop(check_every settings)
        var s = Session()
        var zero: List[Int64] = [0]
        var ids = 0
        var nxt = _next_token(s, 5, zero, 1, ids)
        var ins: List[Int] = [ids]
        var outs: List[Int] = [nxt]
        var body = s_capture(s, ins, outs)
        var fk: List[String] = ["shape", "value"]
        var fv = List[SchemaValue]()
        var shape: List[Int64] = [1, 1]
        fv.append(named_integers(shape, 0))
        fv.append(named_float(1.0))
        var one = s_op(s.member, 74, fk, fv)
        var couts: List[Int] = [one]
        var cond = s_capture(s, ins, couts)
        var keys: List[String] = ["condition", "max_iterations", "check_every"]
        var values = List[SchemaValue]()
        values.append(cond.member.estimator_value())
        values.append(named_int(3))
        values.append(named_int(everies[e]))
        var arrays = List[NdArg]()
        arrays.append(nd_i64(zero, ints2(1, 1)))
        var words = List[Int64]()
        var flags: List[Bool] = [False, True, True]
        var r = p_call(body.member, 2007, keys, values, arrays, flags, words)
        # the condition Program lives through the call that names its handle (AGENTS.md part 6: its last named use was
        # estimator_value(); box run 0090, program row 2: "condition must be a Program (got a )")
        _ = cond.member.handle
        require(Int(words[1]) == 3, "while_loop ran " + String(words[1]) + " iterations, not 3")
        var o = first_field(r, String("outputs"))
        require(o >= 0 and r.dtype_of(r.name_at(o)) == MEMBER_I32, "while_loop's carried state is not int32")
        require(r.ints(r.name_at(o))[0] == 3, "while_loop's carried state is not 3")
        _ = len(zero)


def _state_reset() raises:
    var s = Session()
    var four: List[Int64] = [4]
    var pos = s_state(s.member, four, ints2(1, 1), True)
    require(s_numpy(s.member, pos).ints(String("array"))[0] == 4, "Session.state(ids=True) does not hold 4")
    var zero: List[Int64] = [0]
    var step = _step_program(s, 3, zero, 1)
    var arrays = List[NdArg]()
    arrays.append(nd_i64(zero, ints2(1, 1)))
    arrays.append(nd_i64(zero, ints2(1, 1)))
    var iterations = 0
    var states: List[Int64] = [Int64(pos)]
    _ = _decode(step, arrays, 1, 0, states, iterations)
    require(s_numpy(s.member, pos).ints(String("array"))[0] == 0, "decode did not reset the state tensor")
    _ = len(four) + len(zero)


def _not_a_state() raises:
    var s = Session()
    var w = s_tensor(s.member, List[Float32](length=1, fill=0.0), ints2(1, 1))
    var zero: List[Int64] = [0]
    var step = _step_program(s, 3, zero, 1)
    var zf = List[Float32](length=1, fill=0.0)
    var arrays = List[NdArg]()
    arrays.append(nd_i64(zero, ints2(1, 1)))
    arrays.append(nd_f32(zf, ints2(1, 1)))
    var keys: List[String] = ["n", "state"]
    var values = List[SchemaValue]()
    values.append(named_int(1))
    var states: List[Int64] = [Int64(w)]
    values.append(named_tensors(states))
    require(p_refusal(step.member, 2008, keys, values, arrays, 3).byte_length() > 0,
            "decode with a plain tensor as its state was admitted")
    _ = len(zero) + len(zf)


# ---- 5 run_dynamic


def _run_dynamic() raises:
    var s = Session()
    var x = s_tensor(s.member, List[Float32](length=6, fill=1.0), ints2(2, 3))
    var y = s_one(s.member, 52, s_two(s.member, 50, x, x))
    var ins: List[Int] = [x]
    var outs: List[Int] = [y]
    var p = s_capture(s, ins, outs)
    var a: List[Float32] = [-2, -1, 0, 1, 2, 3]
    var want: List[Float32] = [4, 1, 0, 1, 4, 9]
    for which in range(3):  # small-loop(plain, optimize, profile)
        var keys = List[String]()
        var values = List[SchemaValue]()
        if which == 1:
            keys.append(String("optimize"))
            values.append(named_bool(True))
        if which == 2:
            keys.append(String("profile"))
            values.append(named_bool(True))
        var arrays = List[NdArg]()
        arrays.append(nd_f32(a, ints2(2, 3)))
        var words = List[Int64]()
        var flags: List[Bool] = [False, False]
        var r = p_call(p.member, 2004, keys, values, arrays, flags, words)
        var o = first_field(r, String("outputs"))
        require(o >= 0 and same_f32(_f32_of(r, o), want), "run_dynamic (form " + String(which) + ") is not relu(a * a)")
        if which == 2:
            var k = r.index(String("profile"))
            require(k >= 0 and has(_text_of(r.bytes_of(String("profile"))), "mojolearn-execution-profile/1"),
                    "the profile does not name mojolearn-execution-profile/1")
    var big = List[Float32](length=1, fill=1.0)
    var nine = List[Int](length=9, fill=1)
    var arrays = List[NdArg]()
    arrays.append(nd_f32(big, nine))
    _refused_with(p_refusal(p.member, 2004, one_key(String("profile")), one_value(named_bool(True)), arrays, 2), "rank",
                  "a rank-9 input")
    _ = len(a) + len(big)


def _f32_of(r: NamedOutputs, k: Int) raises -> List[Float32]:
    var data = r.bytes_of(r.name_at(k))
    var n = len(data) // 4
    var out = List[Float32](length=n, fill=0.0)
    var p = data.unsafe_ptr().bitcast[Float32]()
    for i in range(n):  # small-loop(a small output)
        out[i] = p[i]
    _ = len(data)
    return out^


def _text_of(data: List[UInt8]) -> String:
    """Stored text bytes (a U8 field, a TEXT field's one value) as a String, the trailing NULs left out."""
    var n = len(data)
    while n > 0 and data[n - 1] == 0:  # small-loop(the trailing end marks)
        n -= 1
    return String(StringSlice(unsafe_from_utf8=Span(data)[:n]))


# ---- 6 a captured program on a cpu session


def _cpu_session_program() raises:
    var s = Session(device=Optional[String](String("cpu")))
    var x = s_tensor(s.member, List[Float32](length=3, fill=0.0), ints2(3, 1))
    var w = s_tensor(s.member, List[Float32](length=1, fill=0.5), ints2(1, 1))
    var ins: List[Int] = [x]
    var outs: List[Int] = [s_two(s.member, 47, x, w)]
    var p = s_capture(s, ins, outs)
    var a: List[Float32] = [1.0, -2.0, 3.5]
    var first = List[List[UInt8]]()
    for k in range(2):  # small-loop(two runs)
        var arrays = List[NdArg]()
        arrays.append(nd_f32(a, ints2(3, 1)))
        var words = List[Int64]()
        var flags: List[Bool] = [False]
        var r = p_call(p.member, 2000, List[String](), List[SchemaValue](), arrays, flags, words)
        if k == 0:
            first = fields_bytes(r)
        else:
            require(len(first) > 0 and same_byte_lists(first, fields_bytes(r)), "a second run gave other bytes")
    _ = len(a)


# ---- 7 / 8 import_model


def _matmul_model(directory: String) raises -> String:
    """x (4, 2) @ w (2, 3) -> y (4, 3), fixed shapes."""
    var inits = List[OnnxTensor]()
    inits.append(t_f32(String("w"), ints2(2, 3), [0.5, -1.0, 0.25, 2.0, 0.0, -0.5]))
    var nodes = List[List[UInt8]]()
    nodes.append(node(String("MatMul"), names2(String("x"), String("w")), names1(String("y")), String("mm"), no_attrs()))
    var ins = List[List[UInt8]]()
    ins.append(value_info(String("x"), ONNX_F32, ints2(4, 2)))
    var outs = List[List[UInt8]]()
    outs.append(value_info(String("y"), ONNX_F32, ints2(4, 3)))
    return write_model(directory, String("mm.onnx"), nodes, inits^, ins, outs, 17)


def _import(source: SchemaValue, device: String) raises -> ImportedProgram:
    var keys = one_key(String("source"))
    var values = List[SchemaValue]()
    values.append(source.copy())
    if device.byte_length() > 0:
        keys.append(String("device"))
        values.append(named_text(device))
    var out = call(String("import_model"), keys, values, List[String](), List[FunctionArray]())
    # (a STATE output: [family, handle], the new state owned by the Member from here)
    return ImportedProgram(wrapped=adopt_output(out, String("program")))


def _import_refusal(source: SchemaValue, device: String) -> String:
    try:
        var p = _import(source, device)
        _ = p.member.family()
    except problem:
        return String(problem)
    return String("")


def _run_imported(mut p: ImportedProgram) raises -> List[List[UInt8]]:
    var x: List[Float32] = [1, 2, 3, 4, 5, 6, 7, 8]
    var arrays = List[MemberMatrix]()
    arrays.append(MemberMatrix(Int(x.unsafe_ptr()), 4, 2, MEMBER_F32))
    var r = p.run(one_key(String("x")), arrays)
    _ = len(x)
    return fields_bytes(r)


def _import_devices() raises:
    var directory = scratch_dir(String("import"))
    try:
        var path = _matmul_model(directory)
        _refused_with(_import_refusal(named_text(path), String("tpu")), "device must be", "import_model(device='tpu')")
        var plain = _import(named_text(path), String(""))
        var want = _run_imported(plain)
        require(len(want) > 0 and len(want[0]) == 4 * 3 * 4, "the default device's output is not (4, 3) float32")
        var here = _import(named_text(path), linked_device_word())
        require(same_byte_lists(_run_imported(here), want), "this column's device gives other bytes than the default")
        var cpu = _import(named_text(path), String("cpu"))
        require(len(_run_imported(cpu)[0]) == 48, "device='cpu' is not served")
    except error:
        drop_dir(directory)
        raise error^
    drop_dir(directory)


def _import_graph() raises:
    var directory = scratch_dir(String("graph"))
    try:
        var path = _matmul_model(directory)
        var by_path = _import(named_text(path), String(""))
        var answer = call(String("importers.onnx.read"), one_key(String("path")), one_value(named_text(path)),
                          List[String](), List[FunctionArray]())  # (not `read`: a reserved word, AGENTS.md part 6)
        var graph = adopt_output(answer, String("graph"))
        var by_graph = _import(graph.estimator_value(), String(""))
        # the read graph lives through the import that names its handle (AGENTS.md part 6; box run 0090, program row 8:
        # "source must be a GraphIR (got a )")
        _ = graph.handle
        require(same_byte_lists(fields_bytes(by_path._io()), fields_bytes(by_graph._io())),
                "the path and the read graph describe other inputs / outputs")
        require(same_byte_lists(_run_imported(by_path), _run_imported(by_graph)),
                "the path and the read graph give other output bytes")
    except error:
        drop_dir(directory)
        raise error^
    drop_dir(directory)


# ---- 9 Sequential checkpoints


def _resume_rows() -> Tuple[List[Float32], List[Float32]]:
    var x = pseudo(120 * 5, 161)
    var y = List[Float32](length=120, fill=0.0)
    for i in range(120):  # small-loop(fixture rows)
        y[i] = x[i * 5] * 2.0 - x[i * 5 + 1] + Float32(0.5) * x[i * 5 + 2]
    return (x^, y^)


def _layer(mut m: Member, query: Int, keys: List[String], values: List[SchemaValue]) raises:
    _ = m.call_named(MEMBER_OP_TRANSFORM, query, MemberMatrix(), MemberMatrix(), MemberMatrix(), keys, values,
                     MemberMatrix(), MemberMatrix())


def _configure(mut m: Member, optimizer: String, lr: Float64, step_schedule: Bool) raises:
    """configure(nn.MSELoss(), optim.<optimizer>(lr=lr)[, optim.StepLR(step_size=1, gamma=0.7)]) (query 108; audit
    w685a: lane w650's object form, which this check's string configure(loss='mse', optimizer=..., lr=...,
    schedule='step', ...) had not reached). Each object is made by name, configure reads its words once, and each is
    named again after the call (a Mojo local is freed at its last named use)."""
    var loss = made(String("MSELoss"), List[String](), List[SchemaValue]())
    var opt = made(optimizer, one_key(String("lr")), one_value(named_float(lr)))
    var keys: List[String] = ["loss", "optimizer"]
    var values = List[SchemaValue]()
    values.append(loss.estimator_value())
    values.append(opt.estimator_value())
    if step_schedule:
        var sk: List[String] = ["step_size", "gamma"]
        var sv = List[SchemaValue]()
        sv.append(named_int(1))
        sv.append(named_float(0.7))
        var sched = made(String("StepLR"), sk, sv)
        keys.append(String("scheduler"))
        values.append(sched.estimator_value())
        _layer(m, 108, keys, values)
        _ = sched.family()
    else:
        _layer(m, 108, keys, values)
    _ = opt.family()
    _ = loss.family()


def _load_file(path: String) raises -> Sequential:
    # (lane w685: Sequential.load, the one loader; from_checkpoint, its second name, removed)
    return Sequential.load(one_key(String("path")), one_value(named_text(path)))


def _checkpoint_refusal(path: String) -> String:
    try:
        var m = _load_file(path)
        _ = m.member.family()
    except problem:
        return String(problem)
    return String("")


def _sequential_checkpoints() raises:
    var directory = scratch_dir(String("seq"))
    try:
        var data = _resume_rows()
        var x = data[0].copy()
        var y = data[1].copy()
        var m = made(String("Sequential"), List[String](), List[SchemaValue]())
        _layer(m, 0, one_key(String("units")), one_value(named_int(8)))
        _layer(m, 3, List[String](), List[SchemaValue]())
        _layer(m, 0, one_key(String("units")), one_value(named_int(1)))
        _configure(m, String("Adam"), 0.02, True)  # (was the strings mse, adam, lr 0.02, schedule step 1, 0.7)
        var seq = Sequential(wrapped=m^)
        seq.fit(x, y, 120, 5, epochs=Optional[Int](1), seed=Optional[Int](0), batch_size=Optional[Int](32))
        var good = directory + "/good.ckpt"
        _ = seq.save(path=Optional[String](good))  # (lane w685: was save_checkpoint; optimizer=True, its default)
        var raw = read_bytes(good)
        var flipped = raw.copy()
        flipped[len(flipped) // 2] ^= 0x01
        write_bytes(directory + "/bad.ckpt", flipped)
        _refused_with(_checkpoint_refusal(directory + "/bad.ckpt"), "CKPT_REFUSE", "a checkpoint with a flipped byte")
        var short = raw.copy()
        short.resize(len(raw) - 5, UInt8(0))
        write_bytes(directory + "/short.ckpt", short)
        _refused_with(_checkpoint_refusal(directory + "/short.ckpt"), "CKPT_REFUSE", "a truncated checkpoint")
        var other = _load_file(good)
        _configure(other.member, String("SGD"), 0.01, False)  # (was the strings mse, sgd, lr 0.01)
        var problem = String("")
        try:
            other.fit(x, y, 120, 5, epochs=Optional[Int](1), resume=Optional[Bool](True))
        except error:
            problem = String(error)
        _refused_with(problem, "resume", "a resume under another optimizer")
    except error:
        drop_dir(directory)
        raise error^
    drop_dir(directory)


# ---- 10 distributed refusals


def _distribute(mut p: Program, devices: List[Int64], opt: Int, shards: Int, mut made_state: List[Int]) raises:
    var keys: List[String] = ["devices", "optimizer"]
    var values = List[SchemaValue]()
    values.append(named_integers(devices, 0))
    values.append(named_int(opt))
    if shards >= 0:
        keys.append(String("logical_shards"))
        values.append(named_int(shards))
    var words = List[Int64]()
    var flags: List[Bool] = [False]
    # (the distributed program: the state output "program", core/schema/nn_session.json distribute)
    _ = admit_core(p.member, MEMBER_OP_PREDICT, 2016, keys, values, List[NdArg](), flags, words, made_state,
                   one_key(String("program")))


def _distribute_refusal(mut p: Program, devices: List[Int64], opt: Int, shards: Int) -> String:
    try:
        var made_state = List[Int]()
        _distribute(p, devices, opt, shards, made_state)
    except problem:
        return String(problem)
    return String("")


def _distributed() raises:
    var directory = scratch_dir(String("dist"))
    try:
        var s = Session(numeric_mode=Optional[String](String("identical")))
        var x = s_tensor(s.member, List[Float32](length=3, fill=0.0), ints2(3, 1))
        var w = s_tensor(s.member, List[Float32](length=1, fill=0.0), ints2(1, 1))
        var ins: List[Int] = [x]
        var outs: List[Int] = [s_two(s.member, 47, x, w)]
        var p = s_capture(s, ins, outs)
        var o = s_optimizer(s.member, String("sgd"), 0.1, List[String](), List[SchemaValue]())
        var twice: List[Int64] = [0, 0]
        _refused_with(_distribute_refusal(p, twice, o, -1), "duplicate", "distribute((0, 0))")
        var once: List[Int64] = [0]
        _refused_with(_distribute_refusal(p, once, o, 0), "logical_shards", "distribute(logical_shards=0)")
        var made_state = List[Int]()
        _distribute(p, once, o, -1, made_state)
        require(len(made_state) >= 2 and made_state[0] != 0, "distribute answered no program")
        var d = DistributedProgram(wrapped=p.member.adopt_made(made_state[0], String("DistributedProgram")))
        var targets = List[Float32](length=2, fill=1.0)
        var inputs = List[Float32](length=3, fill=1.0)
        var arrays = List[MemberMatrix]()
        arrays.append(MemberMatrix(Int(inputs.unsafe_ptr()), 3, 1, MEMBER_F32))
        var problem = String("")
        try:
            _ = d.fit(MemberMatrix(Int(targets.unsafe_ptr()), 2, 1, MEMBER_F32), arrays)
        except error:
            problem = String(error)
        _ = len(targets) + len(inputs)
        _refused_with(problem, "sample count", "2 target rows for 3 input rows")
        var path = directory + "/damaged.ckpt"
        var words = List[Int64]()
        _ = d.save(words, path=Optional[String](path))
        var data = read_bytes(path)
        data[len(data) // 2] ^= 1
        write_bytes(path, data)
        problem = String("")
        try:
            var back = s.load_distributed(path=Optional[String](path))
            _ = back.family()
        except error:
            problem = String(error)
        require(problem.byte_length() > 0, "a damaged distributed checkpoint loaded")
    except error:
        drop_dir(directory)
        raise error^
    drop_dir(directory)


# ---- batch-source training (11-18)


def _shards(root: String, first_line: String, lengths: List[Int], scale: Float32, seal: Bool) raises -> String:
    """One shard under root (the old `_shards`): steps = scale * arange(sum(lengths) * F) / 10 as (rows, F), offsets
    of the lengths, index.txt of `first_line` and 'shard a'; sealed by ops.BatchSource.seal when `seal`."""
    if not isdir(root):
        mkdir(root, 0o700)
    var total = 0
    for i in range(len(lengths)):  # small-loop(records)
        total += lengths[i]
    var steps = List[Float32](length=total * F, fill=0.0)
    for i in range(total * F):  # small-loop(fixture values)
        steps[i] = scale * Float32(i) / Float32(10.0)
    write_bytes(root + "/a.steps.npy", npy_f32(ints2(total, F), steps))
    var offsets = List[Int64](capacity=len(lengths) + 1)
    offsets.append(0)
    for i in range(len(lengths)):  # small-loop(records)
        offsets.append(offsets[i] + Int64(lengths[i]))
    var one: List[Int] = [len(offsets)]
    write_bytes(root + "/a.offsets.npy", npy_i64(one, offsets))
    write_text(root + "/index.txt", first_line + "\nshard a\n")
    if seal:
        var sealed = call(String("ops.BatchSource.seal"), one_key(String("path")), one_value(named_text(root)),
                          List[String](), List[FunctionArray]())
        _ = len(sealed.names)
    return root


def _lengths() -> List[Int]:
    var l: List[Int] = [1, 3, 2, 4]
    return l^


def _source(root: String, keys: List[String], values: List[SchemaValue]) raises -> BatchSource:
    var k: List[String] = ["path", "batch_size"]
    var v = List[SchemaValue]()
    v.append(named_text(root))
    v.append(named_int(2))
    for i in range(len(keys)):  # small-loop(the source's settings)
        k.append(keys[i])
        v.append(values[i].copy())
    return BatchSource(wrapped=made(String("BatchSource"), k, v))


def _plain_source(root: String) raises -> BatchSource:
    return _source(root, List[String](), List[SchemaValue]())


def _state_text(mut src: BatchSource) raises -> String:
    var r = src.state_dict()
    var k = r.index(String("state"))
    if k < 0:
        k = 0
    return _text_of(r.bytes_of(r.name_at(k)))


def _consumed(mut src: BatchSource) raises -> Int:
    return json_int(_state_text(src), String("consumed"))


struct Trained(Movable):
    """A session, its loss program over (xs (2, 4, F), xl (2, 1)) and w (F, 1) = 0.25 (the old `_program`)."""

    var session: Session
    var program: Program
    var w: Int

    def __init__(out self, fixed: Bool) raises:
        var s = Session()
        var w = s_tensor(s.member, List[Float32](length=F, fill=0.25), ints2(F, 1))
        var xs = s_tensor(s.member, List[Float32](length=2 * 4 * F, fill=0.0), ints3(2, 4, F))
        var xl = s_tensor(s.member, List[Float32](length=2, fill=0.0), ints2(2, 1))
        var shape = ints2(8, F) if fixed else ints2(-1, F)
        var flat = s_reshape(s.member, xs, shape)
        var mm = s_two(s.member, 47, flat, w)
        var loss = s_two(s.member, 48, s_one(s.member, 87, mm), s_one(s.member, 87, xl))
        var ins: List[Int] = [xs, xl]
        var outs: List[Int] = [loss]
        var p = s_capture(s, ins, outs)
        self.session = s^
        self.program = p^
        self.w = w


def _fit_keys(mut src: BatchSource, opt: Int, w: Int, extra_keys: List[String],
              extra_values: List[SchemaValue], with_source: Bool) raises -> Tuple[List[String], List[SchemaValue]]:
    var keys: List[String] = ["optimizer", "parameters", "loss"]
    var values = List[SchemaValue]()
    values.append(named_int(opt))
    var ws: List[Int64] = [Int64(w)]
    values.append(named_tensors(ws))
    values.append(named_text("output"))
    if with_source:
        keys.append(String("source"))
        values.append(src.member.estimator_value())
    for i in range(len(extra_keys)):  # small-loop(the fit's other keywords)
        keys.append(extra_keys[i])
        values.append(extra_values[i].copy())
    return (keys^, values^)


def _fit_source(mut p: Program, mut src: BatchSource, opt: Int, w: Int, steps: Int) raises:
    var ek = one_key(String("steps"))
    var ev = one_value(named_int(steps))
    var kv = _fit_keys(src, opt, w, ek, ev, True)
    var words = List[Int64]()
    var flags: List[Bool] = [False, False, True]
    _ = p_call(p.member, 2009, kv[0], kv[1], List[NdArg](), flags, words)


def _fit_refusal(mut p: Program, mut src: BatchSource, opt: Int, w: Int, keys: List[String], values: List[SchemaValue],
                 with_source: Bool, arrays: List[NdArg]) -> String:
    try:
        var kv = _fit_keys(src, opt, w, keys, values, with_source)
        var words = List[Int64]()
        var flags: List[Bool] = [False, False, True]
        _ = p_call(p.member, 2009, kv[0], kv[1], arrays, flags, words)
    except problem:
        return String(problem)
    return String("")


def _save_training(mut p: Program, path: String, opt: Int, mut src: BatchSource) raises:
    var keys: List[String] = ["path", "optimizer", "source"]
    var values = List[SchemaValue]()
    values.append(named_text(path))
    values.append(named_int(opt))
    values.append(src.member.estimator_value())
    var words = List[Int64]()
    var flags: List[Bool] = [True]
    _ = p_call(p.member, 2012, keys, values, List[NdArg](), flags, words)


def _save_refusal(mut p: Program, path: String, opt: Int, mut src: BatchSource) -> String:
    try:
        _save_training(p, path, opt, src)
    except problem:
        return String(problem)
    return String("")


struct Loaded(Movable):
    """What Session.load_training answers: the program (a NEW state), the optimizer id and the parameter handles."""

    var program: Program
    var optimizer: Int
    var parameters: List[Int]

    def __init__(out self, var program: Program, optimizer: Int, var parameters: List[Int]):
        self.program = program^
        self.optimizer = optimizer
        self.parameters = parameters^


def _load_training(mut s: Session, path: String, mut src: BatchSource) raises -> Loaded:
    var keys: List[String] = ["path", "source"]
    var values = List[SchemaValue]()
    values.append(named_text(path))
    values.append(src.member.estimator_value())
    var words = List[Int64]()
    var made_state = List[Int]()
    var flags: List[Bool] = [False, True, False]
    var r = admit_core(s.member, MEMBER_OP_PREDICT, 1270, keys, values, List[NdArg](), flags, words, made_state,
                       one_key(String("program")))
    require(len(made_state) >= 2 and made_state[0] != 0, "load_training answered no program")
    var params = List[Int]()
    if r.index(String("parameters")) >= 0:
        params = r.ints(String("parameters"))
    return Loaded(Program(wrapped=s.member.adopt_made(made_state[0], String("Program"))), Int(words[1]), params^)


def _load_refusal(mut s: Session, path: String, mut src: BatchSource) -> String:
    try:
        var l = _load_training(s, path, src)
        _ = l.optimizer
    except problem:
        return String(problem)
    return String("")


def _with_dir(word: String) raises -> String:
    return scratch_dir(word)


def _drop_tree(directory: String, subs: List[String]):
    for i in range(len(subs)):  # small-loop(the shard directories)
        drop_dir(directory + "/" + subs[i])
    drop_dir(directory)


def _fit_source_refusals(directory: String) raises:
    var root = _shards(directory + "/d", String("mojolearn-batch-shards v1"), _lengths(), 1.0, True)
    var src = _plain_source(root)
    var t = Trained(False)
    var opt = s_optimizer(t.session.member, String("sgd"), 0.1, List[String](), List[SchemaValue]())
    var xs = List[Float32](length=2 * 4 * F, fill=0.0)
    var xl = List[Float32](length=2, fill=0.0)
    var with_x = List[NdArg]()
    with_x.append(nd_f32(xs, ints3(2, 4, F)))
    _refused_with(_fit_refusal(t.program, src, opt, t.w, List[String](), List[SchemaValue](), True, with_x),
                  "takes no arrays", "a fit with a source and arrays")
    var both = List[NdArg]()
    both.append(nd_f32(xs, ints3(2, 4, F)))
    both.append(nd_f32(xl, ints2(2, 1)))
    _refused_with(_fit_refusal(t.program, src, opt, t.w, one_key(String("steps")), one_value(named_int(1)), False, both),
                  "steps applies to a source", "steps without a source")
    var none = List[NdArg]()
    _refused_with(_fit_refusal(t.program, src, opt, t.w, one_key(String("tol")), one_value(named_float(1e-4)), True, none),
                  "tol", "tol with a source")
    _refused_with(_fit_refusal(t.program, src, opt, t.w, one_key(String("batch_size")), one_value(named_int(64)), True,
                               none), "omit batch_size or open the source with batch_size=64", "batch_size=64")
    _refused_with(_fit_refusal(t.program, src, opt, t.w, one_key(String("shuffle")), one_value(named_bool(False)), True,
                               none), "omit shuffle", "shuffle=False")
    _refused_with(_fit_refusal(t.program, src, opt, t.w, one_key(String("seed")), one_value(named_int(7)), True, none),
                  "omit seed", "seed=7")
    require(_consumed(src) == 0, "a refused fit consumed a batch")
    var bk: List[String] = ["batch_size", "steps"]
    var bv = List[SchemaValue]()
    bv.append(named_int(2))
    bv.append(named_int(1))
    require(_fit_refusal(t.program, src, opt, t.w, bk, bv, True, none).byte_length() == 0,
            "the source's own batch_size was refused")
    require(_consumed(src) == 1, "a fit of one step did not consume one batch")
    _ = len(xs) + len(xl)


def _centered_rmsprop(directory: String) raises:
    var root = _shards(directory + "/d", String("mojolearn-batch-shards v1"), _lengths(), 1.0, True)
    var no_shuffle_k = one_key(String("shuffle"))
    var no_shuffle_v = one_value(named_bool(False))
    var src = _source(root, no_shuffle_k, no_shuffle_v)
    var path = directory + "/run.ckpt"
    var straight = List[UInt8]()
    var t = Trained(False)
    var ok: List[String] = ["centered", "momentum"]
    var ov = List[SchemaValue]()
    ov.append(named_bool(True))
    ov.append(named_float(0.5))
    var opt = s_optimizer(t.session.member, String("rmsprop"), 0.05, ok, ov)
    _fit_source(t.program, src, opt, t.w, 1)
    _save_training(t.program, path, opt, src)
    _fit_source(t.program, src, opt, t.w, 1)
    var sr = s_numpy(t.session.member, t.w)
    straight = sr.bytes_of(sr.name_at(0))
    var d = Session()
    var fresh = _source(root, no_shuffle_k, no_shuffle_v)
    var loaded = _load_training(d, path, fresh)
    require(len(loaded.parameters) == 1, "load_training answered " + String(len(loaded.parameters)) + " parameters")
    _fit_source(loaded.program, fresh, loaded.optimizer, loaded.parameters[0], 1)
    var lr = s_numpy(d.member, loaded.parameters[0])
    require(same_bytes(lr.bytes_of(lr.name_at(0)), straight),
            "the resumed centered RMSprop step differs from the uninterrupted one")


def _load_state_settings(directory: String) raises:
    var root = _shards(directory + "/d", String("mojolearn-batch-shards v1"), _lengths(), 1.0, True)
    var src = _source(root, one_key(String("seed")), one_value(named_int(1)))
    var state = _state_text(src)
    var other = _source(root, one_key(String("seed")), one_value(named_int(2)))
    var problem = String("")
    try:
        _ = other.load_state_dict(state=Optional[Value](Value.text(state)))
    except error:
        problem = String(error)
    _refused_with(problem, "not the one", "a state of another seed")
    var bad = state.replace("mojolearn-batch-shards v1", "other")
    problem = String("")
    try:
        _ = src.load_state_dict(state=Optional[Value](Value.text(bad)))
    except error:
        problem = String(error)
    _refused_with(problem, "format words", "a state of other format words")


def _fixed_length(directory: String) raises:
    var root = _shards(directory + "/d", String("mojolearn-batch-shards v1"), _lengths(), 1.0, True)
    var src = _source(root, one_key(String("shuffle")), one_value(named_bool(False)))
    var t = Trained(True)
    var opt = s_optimizer(t.session.member, String("sgd"), 0.1, List[String](), List[SchemaValue]())
    require(_fit_refusal(t.program, src, opt, t.w, one_key(String("steps")), one_value(named_int(1)), True,
                         List[NdArg]()).byte_length() > 0, "a program fixed to length 4 trained on a batch of 3")


def _unsealed(directory: String) raises:
    var root = _shards(directory + "/d", String("mojolearn-batch-shards v1"), _lengths(), 1.0, False)
    var src = _plain_source(root)
    var t = Trained(False)
    var opt = s_optimizer(t.session.member, String("adam"), 0.01, List[String](), List[SchemaValue]())
    _fit_source(t.program, src, opt, t.w, 1)
    var problem = _save_refusal(t.program, directory + "/run.ckpt", opt, src)
    _refused_with(problem, "records no content digest", "save_training of unsealed shards")
    _refused_with(problem, "BatchSource.seal", "save_training of unsealed shards")
    problem = String("")
    try:
        _ = src.load_state_dict(state=Optional[Value](Value.text(_state_text(src))))
    except error:
        problem = String(error)
    _refused_with(problem, "records no content digest", "load_state_dict of unsealed shards")


def _trained_checkpoint(root: String, path: String, mut src: BatchSource) raises:
    var t = Trained(False)
    var opt = s_optimizer(t.session.member, String("adam"), 0.01, List[String](), List[SchemaValue]())
    _fit_source(t.program, src, opt, t.w, 1)
    _save_training(t.program, path, opt, src)
    _ = root


def _replacement(directory: String) raises:
    var root = _shards(directory + "/d", String("mojolearn-batch-shards v1"), _lengths(), 1.0, True)
    var other_root = _shards(directory + "/e", String("mojolearn-batch-shards v1"), _lengths(), 2.0, True)
    var path = directory + "/run.ckpt"
    var trained = _plain_source(root)
    _trained_checkpoint(root, path, trained)
    var state = _state_text(trained)
    var d = Session()
    var replaced = _plain_source(other_root)
    require(replaced.n_records() == trained.n_records() and replaced.n_batches() == trained.n_batches()
            and replaced.max_length() == trained.max_length(), "the replacement shards are not the same shape")
    _refused_with(_load_refusal(d, path, replaced), "not the data the checkpoint was saved with",
                  "load_training of replacement shards")
    require(_consumed(replaced) == 0, "a refused load moved the replacement source")
    var problem = String("")
    try:
        _ = replaced.load_state_dict(state=Optional[Value](Value.text(state)))
    except error:
        problem = String(error)
    _refused_with(problem, "not the data", "load_state_dict of replacement shards")
    var again = _plain_source(root)
    _ = _load_training(d, path, again)
    require(_consumed(again) == 1, "the original shards did not resume at one consumed batch")


def _mapping(directory: String) raises:
    var root = _shards(directory + "/d", String("mojolearn-batch-shards v1"), _lengths(), 1.0, True)
    var path = directory + "/run.ckpt"
    var src = _plain_source(root)
    _trained_checkpoint(root, path, src)
    var d = Session()
    var masked_fields: List[String] = ["steps", "mask"]
    var masked = _source(root, one_key(String("inputs")), one_value(named_texts(masked_fields)))
    _refused_with(_load_refusal(d, path, masked), "are not the fields", "inputs (steps, mask)")
    var swapped_fields: List[String] = ["lengths", "steps"]
    var swapped = _source(root, one_key(String("inputs")), one_value(named_texts(swapped_fields)))
    _refused_with(_load_refusal(d, path, swapped), "are not the fields", "inputs (lengths, steps)")
    var again = _source(root, one_key(String("inputs")), one_value(named_texts(masked_fields)))
    var problem = String("")
    try:
        _ = again.load_state_dict(state=Optional[Value](Value.text(_state_text(src))))
    except error:
        problem = String(error)
    _refused_with(problem, "are not the fields", "load_state_dict under inputs (steps, mask)")


def _save_replaces(directory: String) raises:
    var root = _shards(directory + "/d", String("mojolearn-batch-shards v1"), _lengths(), 1.0, True)
    var path = directory + "/run.ckpt"
    var previous = directory + "/previous.ckpt"
    var src = _plain_source(root)
    var t = Trained(False)
    var opt = s_optimizer(t.session.member, String("adam"), 0.01, List[String](), List[SchemaValue]())
    _fit_source(t.program, src, opt, t.w, 1)
    _save_training(t.program, path, opt, src)
    var linked = external_call["link", c_int](path.as_c_string_slice().unsafe_ptr(),
                                              previous.as_c_string_slice().unsafe_ptr())
    require(linked == 0, "the hard link to the first checkpoint was not made")
    var first = read_bytes(previous)
    _fit_source(t.program, src, opt, t.w, 1)
    _save_training(t.program, path, opt, src)
    require(same_bytes(read_bytes(previous), first), "the second save wrote into the first checkpoint")
    require(not same_bytes(read_bytes(path), first), "the second save did not replace the checkpoint")
    var names = listdir(directory)
    require(len(names) == 3, "the directory holds " + String(len(names)) + " entries, not d, previous.ckpt, run.ckpt")
    var d = Session()
    var fresh = _plain_source(root)
    _ = _load_training(d, previous, fresh)
    require(_consumed(fresh) == 1, "the first checkpoint does not resume at 1")
    _ = _load_training(d, path, fresh)
    require(_consumed(fresh) == 2, "the second checkpoint does not resume at 2")


def _in_dir(which: Int) raises:
    var directory = scratch_dir(String("bs") + String(which))
    var subs: List[String] = ["d", "e"]
    try:
        if which == 11:
            _fit_source_refusals(directory)
        elif which == 12:
            _centered_rmsprop(directory)
        elif which == 13:
            _load_state_settings(directory)
        elif which == 14:
            _fixed_length(directory)
        elif which == 15:
            _unsealed(directory)
        elif which == 16:
            _replacement(directory)
        elif which == 17:
            _mapping(directory)
        else:
            _save_replaces(directory)
    except error:
        _drop_tree(directory, subs)
        raise error^
    _drop_tree(directory, subs)


def program_case(index: Int) raises:
    if index == 0:
        _decode_steps()
    elif index == 1:
        _decode_zero()
    elif index == 2:
        _while_loop()
    elif index == 3:
        _state_reset()
    elif index == 4:
        _not_a_state()
    elif index == 5:
        _run_dynamic()
    elif index == 6:
        _cpu_session_program()
    elif index == 7:
        _import_devices()
    elif index == 8:
        _import_graph()
    elif index == 9:
        _sequential_checkpoints()
    elif index == 10:
        _distributed()
    elif index == 19:
        _run_if()
    elif index == 20:
        _mesh_block()
    else:
        _in_dir(index)


# ---- 19 run_if (2026-12-16: the method had no call that succeeds)


def _run_if() raises:
    var s = Session()
    var x = s_tensor(s.member, List[Float32](length=3, fill=0.0), ints2(1, 3))
    var square = s_two(s.member, 50, x, x)
    var twice = s_two(s.member, 48, x, x)
    var total = s_one(s.member, 87, x)
    var ins: List[Int] = [x]
    var body_outs: List[Int] = [square]
    var other_outs: List[Int] = [twice]
    var cond_outs: List[Int] = [total]
    var body = s_capture(s, ins, body_outs)
    var other = s_capture(s, ins, other_outs)
    var cond = s_capture(s, ins, cond_outs)
    var taken: List[Float32] = [1, 2, 3]  # sum 6: the condition holds, the body x * x
    var not_taken: List[Float32] = [1, -1, 0]  # sum 0: otherwise, x + x
    var want_taken: List[Float32] = [1, 4, 9]
    var want_other: List[Float32] = [2, -2, 0]
    for optimize in range(2):  # small-loop(plain, optimize=True: the same answers)
        for which in range(2):  # small-loop(the two inputs)
            var keys: List[String] = ["condition", "otherwise"]
            var values = List[SchemaValue]()
            values.append(cond.member.estimator_value())
            values.append(other.member.estimator_value())
            if optimize == 1:
                keys.append(String("optimize"))
                values.append(named_bool(True))
            var arrays = _one_f32(taken)
            var want = want_taken.copy()
            if which == 1:
                arrays = _one_f32(not_taken)
                want = want_other.copy()
            var words = List[Int64]()
            var flags: List[Bool] = [False]
            var r = p_call(body.member, 2003, keys, values, arrays, flags, words)
            var o = first_field(r, String("outputs"))
            require(o >= 0 and same_f32(_f32_of(r, o), want), "run_if (optimize " + String(optimize) + ", input "
                    + String(which) + ") did not run the branch its condition chose")
    _refused_with(p_refusal(body.member, 2003, one_key(String("condition")), one_value(cond.member.estimator_value()),
                            _one_f32(taken), 1), "otherwise", "run_if without otherwise")
    # the condition and otherwise Programs live through the calls that name their handles (AGENTS.md part 6)
    _ = cond.member.handle
    _ = other.member.handle
    _ = len(taken) + len(not_taken)


def _one_f32(values: List[Float32]) -> List[NdArg]:
    var arrays = List[NdArg]()
    arrays.append(nd_f32(values, ints2(1, 3)))
    return arrays^


# ---- 20 Session.mesh_block (2026-12-16: the method had no call that succeeds)
# GraphCast's block (autograd/gnn_edge.mojo gnn_mesh_block) with weights chosen so the answer is derived by hand: every
# width 2; the grid embedder is identity-identity (its LayerNorm gamma 1, beta 0), so vg = LN(act(x)); every other MLP
# but two has LayerNorm gamma 0 and beta 0 (a zero update: the residuals keep vg, and vm is 0); the mesh-to-grid edge
# MLP answers its LayerNorm beta [1, 0] for every edge, so a grid node with k incoming edges aggregates [k, 0]; the
# mesh-to-grid node MLP takes that aggregate (W1 picks it, W2 the identity, gamma 1, beta 0): [n, -n] with
# n = (a / 2) / sqrt(a * a / 4 + eps), a = act(k); the output MLP is identity-identity: out = act(vg + [n, -n]).


def _act(v: Float64, relu: Bool) -> Float64:
    if relu:
        return v if v > 0.0 else 0.0
    return v / (1.0 + exp(-v))


def _mesh_want(xg: List[Float32], k: List[Int], relu: Bool, eps: Float64) -> List[Float64]:
    var out = List[Float64]()
    for i in range(len(k)):  # small-loop(three grid nodes)
        var a0 = _act(Float64(xg[2 * i]), relu)
        var a1 = _act(Float64(xg[2 * i + 1]), relu)
        var m = (a0 + a1) / 2.0
        var v = ((a0 - m) * (a0 - m) + (a1 - m) * (a1 - m)) / 2.0
        var g0 = (a0 - m) / sqrt(v + eps)
        var g1 = (a1 - m) / sqrt(v + eps)
        var a = _act(Float64(k[i]), relu)
        var n = (a / 2.0) / sqrt(a * a / 4.0 + eps)
        out.append(_act(g0 + n, relu))
        out.append(_act(g1 - n, relu))
    return out^


def _mlp(mut s: Session, mut weights: List[Int64], w1: List[Float32], fan_in: Int, gamma: List[Float32],
         beta: List[Float32], norm: Bool) raises:
    """One MLP's weights appended: W1 (fan_in, 2), b1 0, W2 the identity, b2 0, and with `norm` LayerNorm (gamma,
    beta)."""
    var eye: List[Float32] = [1, 0, 0, 1]
    var zero2 = List[Float32](length=2, fill=0.0)
    weights.append(Int64(s_tensor(s.member, w1, ints2(fan_in, 2))))
    weights.append(Int64(s_tensor(s.member, zero2, ints2(1, 2))))
    weights.append(Int64(s_tensor(s.member, eye, ints2(2, 2))))
    weights.append(Int64(s_tensor(s.member, zero2, ints2(1, 2))))
    if norm:
        weights.append(Int64(s_tensor(s.member, gamma, ints2(1, 2))))
        weights.append(Int64(s_tensor(s.member, beta, ints2(1, 2))))


def _mesh_block() raises:
    var s = Session()
    var xg: List[Float32] = [1.0, 3.0, -2.0, 0.5, 0.25, 2.0]
    var k: List[Int] = [1, 2, 0]  # mesh-to-grid edges into each grid node
    var grid = s_tensor(s.member, xg, ints2(3, 2))
    var mesh = s_tensor(s.member, List[Float32](length=4, fill=0.5), ints2(2, 2))
    var e1 = s_tensor(s.member, List[Float32](length=4, fill=1.0), ints2(2, 2))
    var g2m_src = s_ids(s.member, [Int64(0), Int64(1)], List[Int](length=1, fill=2))
    var g2m_dst = s_ids(s.member, [Int64(0), Int64(1)], List[Int](length=1, fill=2))
    var e2 = s_tensor(s.member, List[Float32](length=2, fill=1.0), ints2(1, 2))
    var mesh_src = s_ids(s.member, [Int64(0)], List[Int](length=1, fill=1))
    var mesh_dst = s_ids(s.member, [Int64(1)], List[Int](length=1, fill=1))
    var e3 = s_tensor(s.member, List[Float32](length=6, fill=1.0), ints2(3, 2))
    var m2g_src = s_ids(s.member, [Int64(0), Int64(0), Int64(1)], List[Int](length=1, fill=3))
    var m2g_dst = s_ids(s.member, [Int64(0), Int64(1), Int64(1)], List[Int](length=1, fill=3))
    var eye: List[Float32] = [1, 0, 0, 1]
    var one0: List[Float32] = [1, 0]
    var ones = List[Float32](length=2, fill=1.0)
    var zeros = List[Float32](length=2, fill=0.0)
    var weights = List[Int64]()
    _mlp(s, weights, eye, 2, ones, zeros, True)  # the grid embedder: LN(act(x))
    for _ in range(4):  # small-loop(the mesh and three edge embedders: zero)
        _mlp(s, weights, List[Float32](length=4, fill=0.0), 2, zeros, zeros, True)
    _mlp(s, weights, List[Float32](length=12, fill=0.0), 6, zeros, zeros, True)  # grid-to-mesh edge
    _mlp(s, weights, List[Float32](length=8, fill=0.0), 4, zeros, zeros, True)  # grid-to-mesh node
    _mlp(s, weights, List[Float32](length=4, fill=0.0), 2, zeros, zeros, True)  # the grid nodes' own update
    _mlp(s, weights, List[Float32](length=12, fill=0.0), 6, zeros, zeros, True)  # processor edge
    _mlp(s, weights, List[Float32](length=8, fill=0.0), 4, zeros, zeros, True)  # processor node
    _mlp(s, weights, List[Float32](length=12, fill=0.0), 6, zeros, one0, True)  # mesh-to-grid edge: [1, 0]
    var pick: List[Float32] = [0, 0, 0, 0, 1, 0, 0, 1]  # rows of [vd, agg]: the aggregate
    _mlp(s, weights, pick, 4, ones, zeros, True)  # mesh-to-grid node
    _mlp(s, weights, eye, 2, ones, zeros, False)  # the output MLP (no LayerNorm)
    require(len(weights) == 76, "mesh_block's weights are 64 + 12 for one processor step, built " + String(len(weights)))
    var forms: List[String] = ["", "relu", "relu"]
    var epss: List[Float64] = [1e-5, 1e-5, 0.5]
    for f in range(3):  # small-loop(the default swish, relu, relu with eps 0.5)
        var keys: List[String] = ["grid_nodes", "mesh_nodes", "grid2mesh", "mesh", "mesh2grid", "weights",
                                  "gnn_msg_steps"]
        var values = List[SchemaValue]()
        values.append(named_int(grid))
        values.append(named_int(mesh))
        values.append(named_integers([Int64(e1), Int64(g2m_src), Int64(g2m_dst)], 0))
        values.append(named_integers([Int64(e2), Int64(mesh_src), Int64(mesh_dst)], 0))
        values.append(named_integers([Int64(e3), Int64(m2g_src), Int64(m2g_dst)], 0))
        values.append(named_tensors(weights))
        values.append(named_int(1))
        if forms[f].byte_length() > 0:
            keys.append(String("activation"))
            values.append(named_text(forms[f]))
        if f == 2:
            keys.append(String("eps"))
            values.append(named_float(epss[f]))
        var h = s_op(s.member, 1302, keys, values)
        var r = s_numpy(s.member, h)
        var got = _f32_of(r, first_field(r, String("array")))
        var want = _mesh_want(xg, k, forms[f] == "relu", epss[f])
        require(len(got) == 6, "mesh_block's answer is not (3, 2)")
        for i in range(6):  # small-loop(six values)
            require(abs(Float64(got[i]) - want[i]) <= 1e-4 * (1.0 + abs(want[i])), "mesh_block (form " + String(f)
                    + ") value " + String(i) + " is " + String(got[i]) + ", the derivation gives " + String(want[i]))
    var bad_keys: List[String] = ["grid_nodes", "mesh_nodes", "grid2mesh", "mesh", "mesh2grid", "weights",
                                  "gnn_msg_steps"]
    var bad = List[SchemaValue]()
    bad.append(named_int(grid))
    bad.append(named_int(mesh))
    bad.append(named_integers([Int64(e1), Int64(g2m_src), Int64(g2m_dst)], 0))
    bad.append(named_integers([Int64(e2), Int64(mesh_src), Int64(mesh_dst)], 0))
    bad.append(named_integers([Int64(e3), Int64(m2g_src), Int64(m2g_dst)], 0))
    bad.append(named_tensors(weights))
    bad.append(named_int(2))
    var said = String("")
    try:
        _ = s_op(s.member, 1302, bad_keys, bad)
    except error:
        said = String(error)
    _refused_with(said, "gnn_msg_steps is 2 but the weights hold 1", "gnn_msg_steps=2 for one step's weights")
    _ = len(xg)


def run_checks() raises:
    check_cases_serial("parity_a program", PARITY_PROGRAM_CASES, program_case)


def test_programs_sessions_and_streamed_training() raises:
    run_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
