# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
"""Byte language models, LanguageModel, a numeric-profile block and checkpoint files at the public boundary (lane
checks-a run 4, 2026-12-09; suite module, no `main`: checks/native_tests/parity_a_public_check.mojo ran it; a linked check of its own since lane parity-link). Old
tests (python_capi/tests/ on origin/archive/python-tests-disaster-20261209): test_parity_byte_lm.py,
test_parity_language_model.py, test_parity_numeric_profile.py, test_parity_models.py. States are made by name
(core/schema/lm_byte.json, nn_sequential.json, nn_blocks.json, lm_causal.json) and their methods called through the
typed wrappers or by query (`call_named`, parity_a_public.mojo `admit_flags` / `admit_named`); checkpoint and
safetensors files are written by the check into a scratch directory it removes. Expected values are the old tests'
literals or equalities of two routes.

    0  oR36 at a shape whose JSON envelope exceeds 2 MiB: export_checkpoint is refused naming 2 MiB; the binary file's
       SHA-256 is the one returned, its size is in (payload, payload + 1 MiB]; a restore has the same arrays and
       metadata
    1  oR37 after one train_step: completed_steps 1, m and v not all zero; the binary file carries m, v, flags and
       completed_steps = next_batch_index = 1
    2  oR38 eight hostile float words survive the file bit for bit
    3  oR39 two saves of one state are the same file (and the same SHA-256)
    4  oR42 from_checkpoint(device='metal') is refused in the device words; a plain restore's device is None
    5  oR46 a device='cpu' trainer's binary checkpoint restores with device='cpu' at step 1, and the next step is 2
       (device='cpu' is served on every column: decided item 8)
    6  oR47 SmallByteLanguageModelTrainer.for_inference (was LanguageModelInference) owns its parameters (its SHA-256
       is the zeros' after the source changes) and logits
       answer (1, 4, 32) finite float32, the same bytes twice, threaded and not
    7  oR48 a device='cpu' LanguageModelTrainer owns its parameters; a step's loss is finite, step_ 1; parameters, m,
       v and the flat gradients are n_total finite values
    8  oR49 inference: next_bytes is the argmax of the last logits; ragged lengths [2, 4] give row 0's first two logits
       and zeros after, row 1 whole; next_bytes with lengths reads each row's last real position; int64 ids are
       admitted; loss_bits is the float32 loss's bits
    9  oR50 a trainer (resident or not) takes the call-scoped step's loss and state bit for bit; a token id of
       vocab_size is refused and changes nothing; logits are (1, 4, 32); a JSON checkpoint restores the parameters
   10  oR288 LanguageModel(config) is a Sequential and has no params_ before a fit
   11  oR289 parameters loaded as the registry vector and by registry name give the same params_ and predictions;
       state_dict's 0.weight / 1.q_proj.weight / 2.down_proj.weight / 3.weight are the named tensors
   12  oR290 refusals: betas 0.9, 3 parameters, a partial dict, evaluate before parameters, lengths of 0 and of 9,
       next_tokens of a dense model, ignore_index 1.5 (a config dict is a Python form: C)
   13  oR291 ignored targets train nothing: a row of -100 targets leaves evaluate, loss_and_grads and the gradients
       unchanged when its inputs change, train_step is finite, all-ignored evaluates to NaN
   14  oR292 two models with the same targets take the same loss and parameters
   15  oR313 a TransformerBlock naming no profile computes fp32_v1's bytes; a fixed15_v1 block reports its profile and
       its backward is refused naming fixed15_v1
   16  oR514 SafetensorsFile: info of w is F32 (2, 3), 6 values, 24 bytes; of b (BF16) 2 values, 4 bytes; close twice;
       a reopened file reads the same; a missing name and bf16='round' are refused
   17  oR515 Checkpoint.open: info, read [[0, 1, 2], [3, 4, 5]], a missing name refused, close, an absent path refused
   18  oR516 TensorInfo size / nbytes of (2, 3) F32 and of a scalar I64; four field refusals
oR518 (ParallelCausalLM after close) is C: the core has no close for a CausalLM (core/schema/lm_causal.json: close
is SafetensorsFile's and Checkpoint's only); releasing a model is the language's release of its handle.
"""
from std.math import isfinite, isnan
from std.memory import bitcast
from std.os.path import getsize
from std.testing import TestSuite
from checks.native_tests.testsuite_base import check_cases_serial, require
from native.parity_a_public import (
    has, expect_words, one_key, one_value, made, pseudo, same_bytes, same_f32, NdArg, nd_f32, admit_flags,
    admit_named, fields_bytes, same_byte_lists, field_shape, shape_is, ints2, ints3, byte_lm_schedule_json,
)
from native.parity_a_files import (
    scratch_dir, drop_dir, write_bytes, write_text, read_bytes, sha256_hex, codec_self_check,
)
from native.parity_a_graphs import json_int, le_bytes
from mojo_api.member import (
    Member, NamedOutputs, TreeValue, Value, named_int, named_float, named_bool, named_text, named_none, named_array,
    named_integers, named_numbers,
)
from mojo_api.estimators_generated import (
    ByteLanguageModelConfig, SmallByteLanguageModelTrainer, LanguageModelTrainer,
    SafetensorsFile, Checkpoint, TensorInfo,
)
from mojo_api.values import MemberMatrix, SchemaValue
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from mojo_api.capi_extern import MEMBER_F32, MEMBER_I32, MEMBER_I64, MEMBER_OP_TRANSFORM, MEMBER_OP_SCORE

comptime PARITY_LM_CASES = 19
comptime N_DEFAULT = 34944


# ---- byte language models


def _schedule() -> SchemaValue:
    return named_text(byte_lm_schedule_json())


def _text_schedule(key: String, value: String) -> SchemaValue:
    """{key: value} as data_schedule's JSON object text."""
    return named_text("{\"" + key + "\": \"" + value + "\"}")


def _f64(values: List[Float32]) -> List[Float64]:
    var out = List[Float64](capacity=len(values))
    for i in range(len(values)):  # small-loop(a model's parameters, once per construction)
        out.append(Float64(values[i]))
    return out^


def _no_k() -> List[String]:
    return List[String]()


def _no_v() -> List[SchemaValue]:
    return List[SchemaValue]()


def _trainer(cls: String, params: List[Float32], var schedule: SchemaValue, shape: Optional[SchemaValue],
             keys: List[String], values: List[SchemaValue]) raises -> Member:
    var k: List[String] = ["parameters", "data_schedule"]
    var v = List[SchemaValue]()
    v.append(named_array(_f64(params), 0))
    v.append(schedule^)
    if shape:
        k.append(String("shape"))
        v.append(shape.value().copy())
    for i in range(len(keys)):  # small-loop(the trainer's settings)
        k.append(keys[i])
        v.append(values[i].copy())
    return made(cls, k, v)


def _small(params: List[Float32], keys: List[String], values: List[SchemaValue]) raises -> SmallByteLanguageModelTrainer:
    return SmallByteLanguageModelTrainer(wrapped=_trainer(String("SmallByteLanguageModelTrainer"), params, _schedule(),
                                                          None, keys, values))


def _default_params(seed: Int) -> List[Float32]:
    var v = pseudo(N_DEFAULT, seed)
    for i in range(N_DEFAULT):  # small-loop(parameters)
        v[i] = v[i] * Float32(0.02)
    return v^


def _ids() -> List[Int32]:
    var x = List[Int32](length=66, fill=0)
    for i in range(66):  # small-loop(token ids)
        x[i] = Int32(i % 256)
    return x^


def _query(mut m: Member, op: Int, query: Int, ids: List[Int32], rows: Int, cols: Int, keys: List[String],
           values: List[SchemaValue]) raises -> NamedOutputs:
    var r = m.call_named(op, query, MemberMatrix(Int(ids.unsafe_ptr()), rows, cols, MEMBER_I32), MemberMatrix(),
                         MemberMatrix(), keys, values, MemberMatrix(), MemberMatrix())
    _ = len(ids)
    return r^


def _train_step(mut m: Member, ids: List[Int32], rows: Int, cols: Int) raises -> NamedOutputs:
    return _query(m, MEMBER_OP_TRANSFORM, 1, ids, rows, cols, _no_k(), _no_v())


def _text(r: NamedOutputs, name: String) raises -> String:
    var k = r.index(name)
    if k < 0:
        return String("")
    # a U8 output the schema marks "text" "utf8" (sha256, state) is answered as ONE TEXT value, NUL-ended
    # (core/member_result.mojo row 32): its NUL is not part of the text (box run 0098, lm rows 0 and 6: the digests
    # compared with their NUL)
    var data = r.bytes_of(name)
    var n = len(data)
    while n > 0 and data[n - 1] == 0:  # small-loop(the trailing NUL)
        n -= 1
    var text = String(StringSlice(unsafe_from_utf8=Span(data)[0:n]))
    _ = len(data)
    return text^


def _bytes_of(r: NamedOutputs, name: String) raises -> List[UInt8]:
    """Field `name`'s bytes as stored (mojolearn_result_get), empty when absent."""
    var k = r.index(name)
    if k < 0:
        return List[UInt8]()
    return r.bytes_of(name)


def _any_set(b: List[UInt8]) -> Bool:
    for i in range(len(b)):  # small-loop(a state's bytes)
        if b[i] != 0:
            return True
    return False


def _arrays_equal(a: NamedOutputs, b: NamedOutputs, what: String) raises:
    var names: List[String] = ["parameters", "m", "v", "flags"]
    for i in range(4):  # small-loop(the state's arrays)
        require(same_bytes(_bytes_of(a, names[i]), _bytes_of(b, names[i])), what + ": " + names[i] + " differs")


def _binary(mut t: SmallByteLanguageModelTrainer, path: String) raises -> String:
    return _text(t.export_checkpoint_binary(path=Optional[String](path)), String("sha256"))


def _restore_binary(path: String, keys: List[String], values: List[SchemaValue]) raises -> SmallByteLanguageModelTrainer:
    var k = one_key(String("path"))
    var v = one_value(named_text(path))
    for i in range(len(keys)):  # small-loop(the restore's settings)
        k.append(keys[i])
        v.append(values[i].copy())
    return SmallByteLanguageModelTrainer.from_checkpoint_binary(k^, v^)


def _round_trip_large(d: String) raises:
    var cfg = ByteLanguageModelConfig(batch=1, length=8, d_model=64, n_heads=4, n_kv=2, head_dim=16, intermediate=128,
                                      n_layers=2, vocab_size=512)
    var n = cfg.n_total()
    require(n * 24 > 2 * 1024 * 1024, "the shape does not exceed the JSON bound")
    var values = List[Float32](length=n, fill=0.0)
    var state = UInt32(0x2545F491)
    for i in range(n):  # small-loop(parameters): the old LCG, non-uniform so a corrupted cell shows
        state = UInt32(1103515245) * state + UInt32(12345)
        values[i] = Float32(Int(state % UInt32(2003))) * Float32(9.765625e-4) - Float32(1.0)
    var t = SmallByteLanguageModelTrainer(wrapped=_trainer(String("SmallByteLanguageModelTrainer"), values, _schedule(),
                                                           Optional[SchemaValue](cfg.member.estimator_value()), _no_k(),
                                                           _no_v()))
    var problem = String("")
    try:
        _ = t.export_checkpoint(path=Optional[String](d + "/refused.json"))
    except error:
        problem = String(error)
    expect_words(problem, "2 MiB", "a JSON checkpoint above 2 MiB")
    var path = d + "/state.byte-lm.bin"
    var digest = _binary(t, path)
    require(digest == sha256_hex(read_bytes(path)), "the returned SHA-256 is not the file's")
    var payload = 12 * n + 4 * cfg.n_tensors()
    var size = Int(getsize(path))
    require(payload < size and size <= payload + 1024 * 1024, "the binary file's size is outside (payload, + 1 MiB]")
    var back = _restore_binary(path, _no_k(), _no_v())
    var before = t.state_dict()
    var after = back.state_dict()
    _arrays_equal(after, before, "the large-shape restore")
    require(_text(after, String("state")) == _text(before, String("state")), "the restore's metadata differs")


def _moments(d: String) raises:
    var t = _small(_default_params(5), _no_k(), _no_v())
    _ = _train_step(t.member, _ids(), 2, 33)
    var state = t.state_dict()
    require(json_int(_text(state, String("state")), String("completed_steps")) == 1, "completed_steps is not 1")
    require(_any_set(_bytes_of(state, String("m"))) and _any_set(_bytes_of(state, String("v"))), "m or v is all zero")
    var path = d + "/after-one-step.bin"
    _ = _binary(t, path)
    var back = _restore_binary(path, _no_k(), _no_v())
    var after = back.state_dict()
    var names: List[String] = ["m", "v", "flags"]
    for i in range(3):  # small-loop(the moments and flags)
        require(same_bytes(_bytes_of(after, names[i]), _bytes_of(state, names[i])), names[i] + " did not cross the file")
    var text = _text(after, String("state"))
    require(json_int(text, String("completed_steps")) == 1 and json_int(text, String("next_batch_index")) == 1,
            "the step cursor did not cross the file")


def _hostile(d: String) raises:
    var words: List[UInt32] = [0x80000000, 0x00000001, 0x80000001, 0x00800000, 0x3F7FFFFF, 0xBF800000, 0x007FFFFF,
                               0x33D6BF95]
    var values = List[Float32](length=N_DEFAULT, fill=0.0)
    for i in range(8):  # small-loop(the hostile words)
        values[i] = bitcast[DType.float32](words[i])
    var t = _small(values, _no_k(), _no_v())
    var path = d + "/hostile.bin"
    _ = _binary(t, path)
    var saved = _bytes_of(t.state_dict(), String("parameters"))
    var back = _restore_binary(path, _no_k(), _no_v())
    require(same_bytes(_bytes_of(back.state_dict(), String("parameters")), saved), "the hostile words did not survive")
    for i in range(8):  # small-loop(the hostile words)
        var b = le_bytes(words[i].cast[DType.uint64](), 4)
        for j in range(4):  # small-loop(a word's bytes)
            require(saved[i * 4 + j] == b[j], "hostile word " + String(i) + " is not stored as given")


def _two_saves(d: String) raises:
    var t = _small(List[Float32](length=N_DEFAULT, fill=0.0), _no_k(), _no_v())
    var a = _binary(t, d + "/a.bin")
    var b = _binary(t, d + "/b.bin")
    require(a == b and same_bytes(read_bytes(d + "/a.bin"), read_bytes(d + "/b.bin")), "two saves differ")


def _restore_device(d: String) raises:
    var t = _small(_default_params(23), _no_k(), _no_v())
    var path = d + "/state.json"
    _ = t.export_checkpoint(path=Optional[String](path))
    var problem = String("")
    try:
        var k: List[String] = ["path", "device"]
        var v = List[SchemaValue]()
        v.append(named_text(path))
        v.append(named_text("metal"))
        var back = SmallByteLanguageModelTrainer.from_checkpoint(k^, v^)
        _ = back.member.family()
    except error:
        problem = String(error)
    expect_words(problem, "device must be 'gpu', 'cpu' or None", "a restore on device='metal'")
    var plain = SmallByteLanguageModelTrainer.from_checkpoint(one_key(String("path")), one_value(named_text(path)))
    require(plain.member.get_param(String("device")).kind == named_none().kind, "a plain restore's device is not None")


def _cpu_restore(d: String) raises:
    var t = _small(_default_params(23), one_key(String("device")), one_value(named_text("cpu")))
    _ = _train_step(t.member, _ids(), 2, 33)
    var path = d + "/state.bin"
    _ = _binary(t, path)
    var back = _restore_binary(path, one_key(String("device")), one_value(named_text("cpu")))
    require(back.member.get_param(String("device")).text == "cpu" and back.step_() == 1, "the cpu restore is not at step 1")
    var r = _train_step(back.member, _ids(), 2, 33)
    require(r.ints(String("step"))[0] == 2, "the step after the restore is not 2")


def _tiny(batch: Int) raises -> ByteLanguageModelConfig:
    return ByteLanguageModelConfig(batch=batch, length=4, d_model=32, n_heads=4, n_kv=2, head_dim=8, intermediate=64,
                                   n_layers=1, vocab_size=32)


def _inference(params: List[Float32], threaded: Bool, threads: Int, batch: Int) raises -> Member:
    var cfg = _tiny(batch)
    # SmallByteLanguageModelTrainer.for_inference (was LanguageModelInference, 2026-12-17). threaded and threads choose
    # CPU threads: on a GPU column they stay at their defaults (a GPU model refuses a setting it would not obey)
    var k: List[String] = ["parameters", "shape"]
    var v = List[SchemaValue]()
    v.append(named_array(_f64(params), 0))
    v.append(cfg.member.estimator_value())
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        k.append(String("threaded"))
        k.append(String("threads"))
        v.append(named_bool(threaded))
        v.append(named_int(threads))
    var m = made(String("SmallByteLanguageModelTrainer.for_inference"), k, v)
    # keep the config's state alive through the construction that reads its handle: Mojo frees a local at its last
    # named use (AGENTS.md part 6), which was the estimator_value() above (box run 0090, lm rows 6-8: "shape must be a
    # ByteLanguageModelConfig")
    _ = cfg.member.handle
    return m^


def _owned_inference() raises:
    var n = _tiny(1).n_total()
    for which in range(2):  # small-loop(serial, threaded)
        var source = List[Float32](length=n, fill=0.0)
        var expected = sha256_hex(_raw(source))
        var m = SmallByteLanguageModelTrainer(wrapped=_inference(source, which == 1, 2, 1))
        require(_sha_field(m) == expected, "parameters_sha256 is not the zeros' SHA-256")
        for i in range(n):  # small-loop(the caller's source)
            source[i] = 7.0
        require(_sha_field(m) == expected, "the model follows a change of the caller's source")
        var tokens: List[Int32] = [1, 3, 5, 7]
        var first = _bytes_of(_query(m.member, MEMBER_OP_TRANSFORM, 4, tokens, 1, 4, _no_k(), _no_v()), String("logits"))
        var second = _bytes_of(_query(m.member, MEMBER_OP_TRANSFORM, 4, tokens, 1, 4, _no_k(), _no_v()), String("logits"))
        require(len(first) == 4 * 1 * 4 * 32 and same_bytes(first, second), "logits are not (1, 4, 32) twice the same")
        var p = first.unsafe_ptr().bitcast[Float32]()
        for i in range(128):  # small-loop(logits)
            require(isfinite(p[i]), "a logit is not finite")
        _ = len(first)


def _sha_field(mut m: SmallByteLanguageModelTrainer) raises -> String:
    var r = m.parameters_sha256()
    if r.field_count() == 0:
        return String("")
    return _text(r, r.name_at(0))


def _raw(values: List[Float32]) -> List[UInt8]:
    var out = List[UInt8](length=4 * len(values), fill=0)
    var p = out.unsafe_ptr().bitcast[Float32]()
    for i in range(len(values)):  # small-loop(values)
        p[i] = values[i]
    return out^


def _host_training() raises:
    var cfg = _tiny(1)
    var n = cfg.n_total()
    var source = List[Float32](length=n, fill=0.0)
    var keys: List[String] = ["device", "resident", "step_result"]
    var values = List[SchemaValue]()
    values.append(named_text("cpu"))
    values.append(named_bool(False))
    values.append(named_text("full"))
    var m = LanguageModelTrainer(wrapped=_trainer(String("LanguageModelTrainer"), source,
                                                  _text_schedule(String("test"), String("host-context")),
                                                  Optional[SchemaValue](cfg.member.estimator_value()), keys, values))
    _ = cfg.member.handle  # the config's state lives through the construction (AGENTS.md part 6)
    for i in range(n):  # small-loop(the caller's source)
        source[i] = 7.0
    var p = m.parameters_()
    for i in range(len(p)):  # small-loop(parameters)
        require(p[i] == 0.0, "the trainer follows a change of the caller's source")
    var tokens: List[Int32] = [1, 3, 5, 7, 9]
    var r = _train_step(m.member, tokens, 1, 5)
    require(isfinite(r.f64(String("loss"))[0]) and m.step_() == 1, "the host step's loss / step_")
    var state = m.export_state()
    require(len(m.parameters_()) == n and len(state.f64(String("m"))) == n and len(state.f64(String("v"))) == n
            and len(r.f64(String("flat_gradients"))) == n, "parameters / m / v / gradients are not n_total values")
    var g = r.f64(String("flat_gradients"))
    for i in range(n):  # small-loop(gradients)
        require(isfinite(g[i]), "a gradient is not finite")


def _ragged() raises:
    var cfg = _tiny(2)
    var params = pseudo(cfg.n_total(), 91)
    for i in range(len(params)):  # small-loop(parameters)
        params[i] = params[i] * Float32(0.02)
    var m = _inference(params, False, 1, 2)
    var tokens: List[Int32] = [1, 3, 5, 7, 2, 4, 6, 8]
    var full = _query(m, MEMBER_OP_TRANSFORM, 4, tokens, 2, 4, _no_k(), _no_v()).f64(String("logits"))
    require(len(full) == 2 * 4 * 32, "logits are not (2, 4, 32)")
    var last = List[Int](length=2, fill=0)
    for r in range(2):  # small-loop(rows)
        last[r] = _argmax(full, (r * 4 + 3) * 32)
    var nb = _query(m, MEMBER_OP_TRANSFORM, 5, tokens, 2, 4, _no_k(), _no_v()).ints(String("next"))
    require(nb[0] == last[0] and nb[1] == last[1], "next_bytes is not the argmax of the last logits")
    var padded = tokens.copy()
    padded[2] = 999
    padded[3] = 999
    var lengths: List[Int64] = [2, 4]
    var lk = one_key(String("lengths"))
    var ragged = _query(m, MEMBER_OP_TRANSFORM, 4, padded, 2, 4, lk, one_value(named_integers(lengths, 0))).f64(String("logits"))
    for j in range(2 * 32):  # small-loop(row 0's real positions)
        require(ragged[j] == full[j], "row 0's real logits differ under lengths")
    for j in range(2 * 32, 4 * 32):  # small-loop(row 0's padding)
        require(ragged[j] == 0.0, "row 0's padding logits are not zero")
    for j in range(4 * 32, 8 * 32):  # small-loop(row 1)
        require(ragged[j] == full[j], "row 1 differs under lengths")
    var nr = _query(m, MEMBER_OP_TRANSFORM, 5, padded, 2, 4, lk, one_value(named_integers(lengths, 0))).ints(String("next"))
    require(nr[0] == _argmax(full, 1 * 32) and nr[1] == _argmax(full, 7 * 32), "next_bytes under lengths")
    var wide: List[Int64] = [3, 1, 4, 2]
    var r64 = m.call_named(MEMBER_OP_TRANSFORM, 4, MemberMatrix(Int(wide.unsafe_ptr()), 2, 2, MEMBER_I64),
                           MemberMatrix(), MemberMatrix(), _no_k(), _no_v(), MemberMatrix(), MemberMatrix())
    _ = len(wide)
    require(len(r64.f64(String("logits"))) == 2 * 2 * 32, "int64 ids are not admitted as (2, 2)")
    # the loss reads ids of exactly the configured [batch, length + 1] = [2, 5] (training/byte_lm_member.mojo
    # `_inference_query`, the door's rule); was one row of a batch-2 model (box run 0098, lm row 8: "ids must be [2, 5]")
    var train: List[Int32] = [1, 3, 5, 7, -100, 2, 4, 6, 8, -100]
    var bits = _query(m, MEMBER_OP_TRANSFORM, 21, train, 2, 5, _no_k(), _no_v()).ints(String("bits"))[0]
    var loss = _query(m, MEMBER_OP_SCORE, 3, train, 2, 5, _no_k(), _no_v()).value
    require(Int(bitcast[DType.uint32](Float32(loss))) == bits, "loss_bits is not the float32 loss's bits")


def _argmax(v: List[Float64], at: Int) -> Int:
    var best = 0
    for j in range(1, 32):  # small-loop(vocabulary)
        if v[at + j] > v[at + best]:
            best = j
    return best


def _sessions(d: String) raises:
    var cfg = _tiny(1)
    var params = pseudo(cfg.n_total(), 91)
    for i in range(len(params)):  # small-loop(parameters)
        params[i] = params[i] * Float32(0.02)
    var tokens: List[Int32] = [1, 3, 5, 7, 9]
    for resident in range(2):  # small-loop(call-scoped, resident)
        var bk: List[String] = ["resident", "step_result"]
        var bv = List[SchemaValue]()
        bv.append(named_bool(False))
        bv.append(named_text("full"))
        var base = SmallByteLanguageModelTrainer(wrapped=_trainer(String("SmallByteLanguageModelTrainer"), params,
            _text_schedule(String("corpus"), String("host-provider-test")),
            Optional[SchemaValue](cfg.member.estimator_value()), bk, bv))
        var base_loss = _train_step(base.member, tokens, 1, 5).f64(String("loss"))
        var reference = base.state_dict()
        var t = SmallByteLanguageModelTrainer(wrapped=_trainer(String("SmallByteLanguageModelTrainer"), params,
            _text_schedule(String("corpus"), String("host-provider-test")),
            Optional[SchemaValue](cfg.member.estimator_value()), one_key(String("resident")),
            one_value(named_bool(resident == 1))))
        _ = cfg.member.handle  # the config's state lives through both constructions (AGENTS.md part 6)
        var loss = _train_step(t.member, tokens, 1, 5).f64(String("loss"))
        require(Float32(loss[0]) == Float32(base_loss[0]), "the session's loss is not the call-scoped one")
        var state = t.state_dict()
        var names: List[String] = ["parameters", "m", "v"]
        for i in range(3):  # small-loop(the state's arrays)
            require(same_bytes(_bytes_of(state, names[i]), _bytes_of(reference, names[i])), names[i] + " differs")
        var invalid = tokens.copy()
        invalid[0] = Int32(32)
        var problem = String("")
        try:
            _ = _train_step(t.member, invalid, 1, 5)
        except error:
            problem = String(error)
        require(problem.byte_length() > 0, "a token id of vocab_size trained")
        var after = t.state_dict()
        require(json_int(_text(after, String("state")), String("completed_steps")) == 1, "a refused step counted")
        for i in range(3):  # small-loop(the state's arrays)
            require(same_bytes(_bytes_of(after, names[i]), _bytes_of(state, names[i])), "a refused step changed " + names[i])
        var head: List[Int32] = [1, 3, 5, 7]
        require(len(_query(t.member, MEMBER_OP_TRANSFORM, 4, head, 1, 4, _no_k(), _no_v()).f64(String("logits"))) == 128,
                "logits are not (1, 4, 32)")
        var path = d + "/cpu" + String(resident) + ".json"
        _ = t.export_checkpoint(path=Optional[String](path))
        var k: List[String] = ["path", "resident"]
        var v = List[SchemaValue]()
        v.append(named_text(path))
        v.append(named_bool(resident == 1))
        var back = SmallByteLanguageModelTrainer.from_checkpoint(k^, v^)
        require(same_bytes(_bytes_of(back.state_dict(), String("parameters")), _bytes_of(state, String("parameters"))),
                "a JSON restore lost the parameters")


# ---- LanguageModel


def _lm_config() raises -> ByteLanguageModelConfig:
    return ByteLanguageModelConfig(batch=4, length=8, d_model=16, n_heads=2, n_kv=1, head_dim=8, intermediate=32,
                                   n_layers=2, vocab_size=32)


def _lm_weights(n: Int) -> List[Float32]:
    var w = List[Float32](length=n, fill=0.0)
    for i in range(n):  # small-loop(parameters)
        w[i] = Float32(i % 17 - 8) * Float32(0.0078125)
    return w^


def _lm_ids(seed: Int) -> List[Int32]:
    """(4, 9) token ids in [0, 32) (a fixed draw)."""
    var v = pseudo(36, 170 + seed)
    var out = List[Int32](length=36, fill=0)
    for i in range(36):  # small-loop(ids)
        out[i] = Int32(Int((v[i] + Float32(1.0)) * Float32(16.0)) % 32)
    return out^


def _cols(ids: List[Int32], first: Int, count: Int) -> List[Int32]:
    """Columns first .. first+count-1 of a (4, 9) id matrix."""
    var out = List[Int32](capacity=4 * count)
    for r in range(4):  # small-loop(rows)
        for c in range(first, first + count):  # small-loop(columns)
            out.append(ids[r * 9 + c])
    return out^


def _lm(keys: List[String], values: List[SchemaValue]) raises -> Member:
    var cfg = _lm_config()
    var k = one_key(String("config"))
    var v = List[SchemaValue]()
    v.append(cfg.member.estimator_value())
    for i in range(len(keys)):  # small-loop(settings)
        k.append(keys[i])
        v.append(values[i].copy())
    var m = made(String("LanguageModel"), k, v)
    _ = cfg.member.handle  # the config's state lives through the construction (AGENTS.md part 6; lm rows 10-14)
    return m^


def _load_vector(mut m: Member, w: List[Float32]) raises:
    var args = List[NdArg]()
    args.append(NdArg(Int(w.unsafe_ptr()), [len(w)], MEMBER_F32))
    var words = List[Int64]()
    _ = admit_named(m, MEMBER_OP_TRANSFORM, 125, _no_k(), _no_v(), args, one_key(String("parameters")), List[Bool](), words)
    _ = len(w)


def _lm_with(w: List[Float32], keys: List[String], values: List[SchemaValue]) raises -> Member:
    var m = _lm(keys, values)
    _load_vector(m, w)
    return m^


def _two(mut m: Member, query: Int, x: List[Int32], y: List[Int32], rows: Int, cols: Int) raises -> NamedOutputs:
    var args = List[NdArg]()
    args.append(NdArg(Int(x.unsafe_ptr()), [rows, cols], MEMBER_I32))
    args.append(NdArg(Int(y.unsafe_ptr()), [rows, cols], MEMBER_I32))
    var words = List[Int64]()
    var r = admit_flags(m, MEMBER_OP_TRANSFORM, query, _no_k(), _no_v(), args, List[Bool](), words)
    _ = len(x) + len(y)
    return r^


def _next_tokens(mut m: Member, x: List[Int32], lengths: List[Int64]) raises -> List[Int]:
    var args = List[NdArg]()
    args.append(NdArg(Int(x.unsafe_ptr()), [4, 8], MEMBER_I32))
    if len(lengths) > 0:
        args.append(NdArg(Int(lengths.unsafe_ptr()), [4], MEMBER_I64))
    var words = List[Int64]()
    var r = admit_flags(m, MEMBER_OP_TRANSFORM, 113, _no_k(), _no_v(), args, List[Bool](), words)
    _ = len(x) + len(lengths)
    return r.ints(String("tokens"))


def _lm_is_sequential() raises:
    var m = _lm(_no_k(), _no_v())
    require(m.estimator() == "Sequential" or m.estimator() == "LanguageModel", "LanguageModel made " + m.estimator())
    var problem = String("")
    try:
        _ = m.attribute_f32(String("params_"))
    except error:
        problem = String(error)
    require(problem.byte_length() > 0, "params_ answered before a fit or a train_step")


def _registry() raises:
    var cfg = _lm_config()
    var w = _lm_weights(cfg.n_total())
    var flat = _lm_with(w, _no_k(), _no_v())
    var reg = cfg.parameter_registry()
    var names = reg.texts(String("names"))
    var offsets = reg.ints(String("offsets"))
    var sizes = reg.ints(String("sizes"))
    # w49-native (job 0104 row 11): each named tensor in its registry shape (flat words `shapes`, each tensor's end in
    # `shape_ends`), as the old door required (bindings/sequential_language_model_unpack.mojo `_lm_same_shape`, 60ae762384):
    # the check passed every tensor flat ([size]) and the core refused "parameters[embed] has the wrong shape"
    var flat_shapes = reg.ints(String("shapes"))
    var shape_ends = reg.ints(String("shape_ends"))
    var pieces = List[List[Float32]]()
    for i in range(len(names)):  # small-loop(registry tensors)
        var piece = List[Float32](capacity=sizes[i])
        for j in range(sizes[i]):  # small-loop(a tensor's values)
            piece.append(w[offsets[i] + j])
        pieces.append(piece^)
    var by_name = _lm(_no_k(), _no_v())
    var args = List[NdArg]()
    for i in range(len(names)):  # small-loop(registry tensors)
        var dims = List[Int]()
        for s in range(shape_ends[i - 1] if i > 0 else 0, shape_ends[i]):  # small-loop(one tensor's shape words)
            dims.append(flat_shapes[s])
        args.append(NdArg(Int(pieces[i].unsafe_ptr()), dims^, MEMBER_F32))
    var words = List[Int64]()
    _ = admit_named(by_name, MEMBER_OP_TRANSFORM, 125, _no_k(), _no_v(), args, names, List[Bool](), words)
    _ = len(pieces)
    require(same_f32(flat.attribute_f32(String("params_")), by_name.attribute_f32(String("params_"))),
            "the vector and the named tensors load other params_")
    var state = flat.call_named(MEMBER_OP_TRANSFORM, 114, MemberMatrix(), MemberMatrix(), MemberMatrix(), _no_k(), _no_v(),
                                MemberMatrix(), MemberMatrix())
    var pairs: List[String] = ["0.weight", "embed", "1.q_proj.weight", "block0.w_q", "2.down_proj.weight", "block1.w_down",
                               "3.weight", "lm_head"]
    for p in range(4):  # small-loop(the four named checks)
        var at = -1
        for i in range(len(names)):  # small-loop(registry tensors)
            if names[i] == pairs[2 * p + 1]:
                at = i
        require(at >= 0, "the registry has no " + pairs[2 * p + 1])
        require(same_bytes(_bytes_of(state, pairs[2 * p]), _raw(pieces[at])), pairs[2 * p] + " is not " + pairs[2 * p + 1])


def _lm_refusal(keys: List[String], values: List[SchemaValue], w: List[Float32]) -> String:
    try:
        var m = _lm(keys, values)
        if len(w) > 0:
            _load_vector(m, w)
    except problem:
        return String(problem)
    return String("")


def _lm_refusals() raises:
    var cfg = _lm_config()
    var n = cfg.n_total()
    var none = List[Float32]()
    var nine: List[Float64] = [0.9]
    require(_lm_refusal(one_key(String("betas")), one_value(named_numbers(nine)), none).byte_length() > 0, "betas 0.9")
    require(_lm_refusal(_no_k(), _no_v(), List[Float32](length=3, fill=0.0)).byte_length() > 0, "three parameters")
    var partial = _lm(_no_k(), _no_v())
    var embed = List[Float32](length=32 * 16, fill=0.0)
    var args = List[NdArg]()
    args.append(NdArg(Int(embed.unsafe_ptr()), [32, 16], MEMBER_F32))
    var words = List[Int64]()
    var problem = String("")
    try:
        _ = admit_named(partial, MEMBER_OP_TRANSFORM, 125, _no_k(), _no_v(), args, one_key(String("embed")), List[Bool](),
                        words)
    except error:
        problem = String(error)
    _ = len(embed)
    require(problem.byte_length() > 0, "a dict of embed alone loaded")
    var ids = _lm_ids(0)
    var empty = _lm(_no_k(), _no_v())
    problem = String("")
    try:
        _ = _two(empty, 112, _cols(ids, 0, 8), _cols(ids, 1, 8), 4, 8)
    except error:
        problem = String(error)
    require(problem.byte_length() > 0, "evaluate before parameters answered")
    var m = _lm_with(_lm_weights(n), _no_k(), _no_v())
    var bad: List[Int64] = [0, 1, 2, 3]
    problem = String("")
    try:
        _ = _next_tokens(m, _cols(ids, 0, 8), bad)
    except error:
        problem = String(error)
    require(problem.byte_length() > 0, "lengths with a 0 answered")
    var long: List[Int64] = [9, 1, 2, 3]
    problem = String("")
    try:
        _ = _next_tokens(m, _cols(ids, 0, 8), long)
    except error:
        problem = String(error)
    require(problem.byte_length() > 0, "lengths of 9 for 8 positions answered")
    var dense = made(String("Sequential"), _no_k(), _no_v())
    _ = dense.call_named(MEMBER_OP_TRANSFORM, 0, MemberMatrix(), MemberMatrix(), MemberMatrix(), one_key(String("units")),
                         one_value(named_int(4)), MemberMatrix(), MemberMatrix())
    _ = dense.call_named(MEMBER_OP_TRANSFORM, 108, MemberMatrix(), MemberMatrix(), MemberMatrix(), one_key(String("loss")),
                         one_value(named_text("mse")), MemberMatrix(), MemberMatrix())
    var ones3 = List[Float32](length=6, fill=1.0)
    var ones4 = List[Float32](length=8, fill=1.0)
    var dargs = List[NdArg]()
    dargs.append(NdArg(Int(ones3.unsafe_ptr()), [2, 3], MEMBER_F32))
    dargs.append(NdArg(Int(ones4.unsafe_ptr()), [2, 4], MEMBER_F32))
    var dwords = List[Int64]()
    _ = admit_flags(dense, MEMBER_OP_TRANSFORM, 122, _no_k(), _no_v(), dargs, List[Bool](), dwords)
    var nargs = List[NdArg]()
    nargs.append(NdArg(Int(ones3.unsafe_ptr()), [2, 3], MEMBER_F32))
    problem = String("")
    try:
        _ = admit_flags(dense, MEMBER_OP_TRANSFORM, 113, _no_k(), _no_v(), nargs, List[Bool](), dwords)
    except error:
        problem = String(error)
    _ = len(ones3) + len(ones4)
    require(problem.byte_length() > 0, "next_tokens of a dense model answered")
    expect_words(_lm_refusal(one_key(String("ignore_index")), one_value(named_float(1.5)), _lm_weights(n)), "ignore_index",
                 "ignore_index=1.5")


def _ignored() raises:
    var n = _lm_config().n_total()
    var keys: List[String] = ["lr", "ignore_index"]
    var values = List[SchemaValue]()
    values.append(named_float(0.01))
    values.append(named_int(-100))
    var m = _lm_with(_lm_weights(n), keys, values)
    var ids = _lm_ids(0)
    var x = _cols(ids, 0, 8)
    var y = _cols(ids, 1, 8)
    for c in range(8):  # small-loop(row 0's targets)
        y[c] = -100
    var first = _two(m, 112, x, y, 4, 8).value
    require(isfinite(first), "evaluate with one ignored row is not finite")
    var other = x.copy()
    for c in range(8):  # small-loop(row 0's inputs)
        other[c] = (other[c] + 7) % 32
    require(_two(m, 112, other, y, 4, 8).value == first, "an ignored row's inputs moved the loss")
    var a = _two(m, 124, x, y, 4, 8)
    var b = _two(m, 124, other, y, 4, 8)
    require(a.value == b.value and same_bytes(_bytes_of(a, String("grads")), _bytes_of(b, String("grads"))),
            "an ignored row's inputs moved loss_and_grads")
    require(isfinite(_two(m, 122, x, y, 4, 8).value), "train_step with an ignored row is not finite")
    var all_ignored = List[Int32](length=32, fill=-100)
    require(isnan(_two(m, 112, x, all_ignored, 4, 8).value), "every target ignored does not evaluate to NaN")


def _same_targets() raises:
    var n = _lm_config().n_total()
    var a = _lm_with(_lm_weights(n), one_key(String("lr")), one_value(named_float(0.01)))
    var b = _lm_with(_lm_weights(n), one_key(String("lr")), one_value(named_float(0.01)))
    var ids = _lm_ids(3)
    var la = _two(a, 122, _cols(ids, 0, 8), _cols(ids, 1, 8), 4, 8).value
    var lb = _two(b, 122, _cols(ids, 0, 8), _cols(ids, 1, 8), 4, 8).value
    require(la == lb and same_f32(a.attribute_f32(String("params_")), b.attribute_f32(String("params_"))),
            "two models with the same targets differ")


# ---- 15 TransformerBlock profiles


def _block(profile: String) raises -> Member:
    var keys = one_key(String("n_heads"))
    var values = one_value(named_int(2))
    if profile.byte_length() > 0:
        keys.append(String("numeric_profile"))
        values.append(named_text(profile))
    var names: List[String] = ["input_layernorm.weight", "post_attention_layernorm.weight", "q_proj.weight",
                               "k_proj.weight", "v_proj.weight", "o_proj.weight", "gate_proj.weight", "up_proj.weight",
                               "down_proj.weight"]
    var shapes: List[List[Int]] = [[8], [8], [8, 8], [8, 8], [8, 8], [8, 8], [16, 8], [16, 8], [8, 16]]
    var data = List[List[Float32]]()
    var arrays = List[MemberMatrix]()
    for i in range(len(names)):  # small-loop(the block's tensors)
        var n = shapes[i][0] * (shapes[i][1] if len(shapes[i]) > 1 else 1)
        var v = pseudo(n, 180 + i)
        for j in range(n):  # small-loop(values)
            v[j] = Float32(1.0) if i < 2 else v[j] * Float32(0.25)
        data.append(v^)
    for i in range(len(names)):  # small-loop(views, after `data` is full)
        arrays.append(MemberMatrix(Int(data[i].unsafe_ptr()), shapes[i][0], shapes[i][1] if len(shapes[i]) > 1 else 0,
                                   MEMBER_F32))
    # the one-call construction: the block made by name, its weights handed to the method the schema names
    var m = Member.with_block(String("TransformerBlock"), keys^, values^, arrays, names, False, MemberMatrix())
    _ = len(data)
    return m^


def _block_forward(mut m: Member, x: List[Float32]) raises -> List[UInt8]:
    var xm = MemberMatrix(Int(x.unsafe_ptr()), 1, 3 * 8, MEMBER_F32)
    xm.steps = 3
    var y = List[Float32](length=24, fill=0.0)
    var ym = MemberMatrix(Int(y.unsafe_ptr()), 1, 3 * 8, MEMBER_F32)
    ym.steps = 3
    var r = m.call_named(MEMBER_OP_TRANSFORM, 0, xm, MemberMatrix(), MemberMatrix(), _no_k(), _no_v(), ym, MemberMatrix())
    _ = len(x)
    if r.field_count() > 0:
        return r.bytes_of(r.name_at(0))
    return _raw(y)


def _profiles() raises:
    var x = pseudo(24, 190)
    var bare = _block(String(""))
    var named = _block(String("fp32_v1"))
    require(same_bytes(_block_forward(bare, x), _block_forward(named, x)), "a bare block does not compute fp32_v1's bytes")
    var b15 = _block(String("fixed15_v1"))
    require(b15.get_param(String("numeric_profile")).text == "fixed15_v1", "a fixed15_v1 block does not report it")
    var xm = MemberMatrix(Int(x.unsafe_ptr()), 1, 24, MEMBER_F32)
    xm.steps = 3
    var problem = String("")
    try:
        _ = b15.call_named(MEMBER_OP_TRANSFORM, 2, xm, xm, MemberMatrix(), _no_k(), _no_v(), MemberMatrix(), MemberMatrix())
    except error:
        problem = String(error)
    _ = len(x)
    expect_words(problem, "fixed15_v1", "the backward of a fixed15_v1 block")
    expect_words(problem, "NotImplementedError", "the backward of a fixed15_v1 block")


# ---- 16-18 checkpoint files


def _safetensors(d: String) raises -> String:
    """w: F32 (2, 3) = 0 .. 5; b: BF16 (2,) = 0x3F80, 0x4000 (the old fixture), in the safetensors layout."""
    var header = String('{"w": {"dtype": "F32", "shape": [2, 3], "data_offsets": [0, 24]}, ')
    header += '"b": {"dtype": "BF16", "shape": [2], "data_offsets": [24, 28]}}'
    var out = le_bytes(UInt64(header.byte_length()), 8)
    for c in header.as_bytes():  # small-loop(the header's bytes)
        out.append(c)
    for i in range(6):  # small-loop(w's values)
        var b = le_bytes(bitcast[DType.uint32](Float32(i)).cast[DType.uint64](), 4)
        for j in range(4):  # small-loop(4 bytes)
            out.append(b[j])
    var bf: List[UInt64] = [0x3F80, 0x4000]
    for i in range(2):  # small-loop(b's values)
        var b = le_bytes(bf[i], 2)
        out.append(b[0])
        out.append(b[1])
    var path = d + "/model.safetensors"
    write_bytes(path, out)
    return path^


def _safetensors_file(d: String) raises:
    var path = _safetensors(d)
    var f = SafetensorsFile(Optional[Value](Value.text(path)))
    var w = TensorInfo(wrapped=f.info(name=Optional[String](String("w"))))
    require(w.name() == "w" and w.dtype() == "F32" and len(w.shape()) == 2 and w.size() == 6 and w.nbytes() == 24,
            "info('w') is not F32 (2, 3), 6 values, 24 bytes")
    var b = TensorInfo(wrapped=f.info(name=Optional[String](String("b"))))
    require(b.nbytes() == 4 and b.size() == 2, "info('b') is not 2 values, 4 bytes")
    var first = fields_bytes(f.read_value(name=Optional[String](String("w"))))
    _ = f.close()
    _ = f.close()
    var again = SafetensorsFile(Optional[Value](Value.text(path)))
    require(same_byte_lists(fields_bytes(again.read_value(name=Optional[String](String("w")))), first),
            "a reopened file reads other bytes")
    var problem = String("")
    try:
        _ = again.info(name=Optional[String](String("missing")))
    except error:
        problem = String(error)
    expect_words(problem, "safetensors holds no tensor missing", "info('missing')")
    problem = String("")
    try:
        _ = again.read_value(name=Optional[String](String("b")), bf16=Optional[String](String("round")))
    except error:
        problem = String(error)
    expect_words(problem, "bf16 must be widen or bits", "bf16='round'")


def _checkpoint(d: String) raises:
    _ = _safetensors(d)
    var ck = Checkpoint.open(one_key(String("path")), one_value(named_text(d)))
    var info = TensorInfo(wrapped=ck.info(name=Optional[String](String("w"))))
    require(info.nbytes() == 24 and info.size() == 6, "Checkpoint info('w') is not 6 values, 24 bytes")
    var r = ck.read_value(name=Optional[String](String("w")))
    var want: List[Float32] = [0, 1, 2, 3, 4, 5]
    require(r.field_count() > 0 and same_bytes(r.bytes_of(r.name_at(0)), _raw(want)), "Checkpoint read('w') is not 0 .. 5")
    var problem = String("")
    try:
        _ = ck.info(name=Optional[String](String("missing")))
    except error:
        problem = String(error)
    expect_words(problem, "checkpoint holds no tensor missing", "Checkpoint info('missing')")
    _ = ck.close()
    problem = String("")
    try:
        var gone = Checkpoint.open(one_key(String("path")), one_value(named_text(d + "/absent")))
        _ = gone.member.family()
    except error:
        problem = String(error)
    expect_words(problem, "checkpoint path does not exist", "an absent checkpoint path")


def _tensor_info_of(name: Value, dtype: String, shape: List[Float64], begin: Int, end: Int) raises -> TensorInfo:
    return TensorInfo(Optional[Value](name.copy()), Optional[Value](Value.text(dtype)), Optional[Value](Value.numbers(shape)),
                      Optional[Value](Value.integer(begin)), Optional[Value](Value.integer(end)),
                      Optional[Value](Value.text(String("model.safetensors"))))


def _info_refusal(name: Value, dtype: String, shape: List[Float64], begin: Int, end: Int) -> String:
    try:
        var i = _tensor_info_of(name, dtype, shape, begin, end)
        _ = i.member.family()
    except problem:
        return String(problem)
    return String("")


def _tensor_info() raises:
    var s23: List[Float64] = [2, 3]
    var info = _tensor_info_of(Value.text(String("w")), String("F32"), s23, 8, 32)
    require(info.size() == 6 and info.nbytes() == 24, "TensorInfo (2, 3) F32 is not 6 values, 24 bytes")
    var scalar = _tensor_info_of(Value.text(String("s")), String("I64"), List[Float64](), 0, 8)
    require(scalar.size() == 1 and scalar.nbytes() == 8, "a scalar I64 TensorInfo is not 1 value, 8 bytes")
    expect_words(_info_refusal(Value.integer(5), String("F32"), s23, 0, 24), "name", "a name of 5")
    var neg: List[Float64] = [-2, 3]
    expect_words(_info_refusal(Value.text(String("w")), String("F32"), neg, 0, 24), "non-negative dimensions",
                 "a dimension of -2")
    expect_words(_info_refusal(Value.text(String("w")), String("F32"), s23, 24, 0), "0 <= begin <= end", "begin 24 end 0")
    expect_words(_info_refusal(Value.text(String("w")), String("F32"), s23, 0, 20), "bytes differ from dtype/shape",
                 "20 bytes for (2, 3) F32")


def lm_case(index: Int) raises:
    if index == 6:
        _owned_inference()
        return
    if index == 7:
        _host_training()
        return
    if index == 8:
        _ragged()
        return
    if index >= 10 and index <= 15:
        if index == 10:
            _lm_is_sequential()
        elif index == 11:
            _registry()
        elif index == 12:
            _lm_refusals()
        elif index == 13:
            _ignored()
        elif index == 14:
            _same_targets()
        else:
            _profiles()
        return
    if index == 18:
        _tensor_info()
        return
    var d = scratch_dir(String("lm") + String(index))
    try:
        if index == 0:
            _round_trip_large(d)
        elif index == 1:
            _moments(d)
        elif index == 2:
            _hostile(d)
        elif index == 3:
            _two_saves(d)
        elif index == 4:
            _restore_device(d)
        elif index == 5:
            _cpu_restore(d)
        elif index == 9:
            _sessions(d)
        elif index == 16:
            _safetensors_file(d)
        else:
            _checkpoint(d)
    except error:
        drop_dir(d)
        raise error^
    drop_dir(d)


def run_checks() raises:
    check_cases_serial("parity_a language models", PARITY_LM_CASES, lm_case)


def test_language_models_and_checkpoint_files() raises:
    run_checks()


def test_check_codec_known_vectors() raises:
    """The check's own SHA-256 (the file digest's reference) against its published vectors."""
    codec_self_check()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
