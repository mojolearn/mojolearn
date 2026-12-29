# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# ============================================================================================================
# THE JOINT AMD + NVIDIA TEST (two GPUs of DIFFERENT vendors, AT THE SAME TIME, training ONE model).
# ONE TIME. AD HOC. NEVER PART OF CI / CD. NEVER PART OF VERIFY. NEVER RUN BY A RELEASE, A BOX TIER OR A WORKFLOW.
# It is run ONCE, by hand, when Andrew asks for it, and its passing record is committed to the repository
# (docs/verification/cross-vendor-training.json), where the release archive (and so Zenodo) holds it.
# Do NOT add it to CI, to verify, to the release tool or to any tier. (Andrew, 2026-12-19 and 2026-12-23.)
# ============================================================================================================
"""THE CROSS-VENDOR TEST (lane w507, 2026-12-19; lane w604, 2026-12-21; Andrew: "a MULTI VENDOR GPU check one time ad
hoc not rerun on every release with evidence stored", "for running amd and nvidia at same time", "it should be for
transformer training"): two different vendors' GPUs (an NVIDIA machine and an AMD machine) train ONE causal transformer
language model AT THE SAME TIME, joined over the network to one Coordinator, and after every step and at the end each
worker's training state equals the other's and each machine's one-device, one-process run of the same logical shards,
bit for bit, in `identical` mode. Started once, on request, by tools/ops/cross_vendor_once.sh
(docs/verification/CROSS_VENDOR_ONCE.md); never by a release step, a verify lane, a box tier or CI. Its recorded result
is the committed document docs/verification/cross-vendor-training.json.

What every release checks on one GPU is the core verify's MULTI-DRIVER CHECK (core/verify_run.mojo): every multi-device
driver run with two ranks on the lane's one device gives the one-device digest. This file is the part that needs two
vendors' GPUs at once, and nothing else.

The C library exports one internal symbol for it, `mojolearn_verify_multi_gpu` (capi/mojolearn_core_capi.mojo; no header
row, no adapter, no public verify entry: tools/ops/check_capi_header.py INTERNAL_EXPORTS), which only the test's program
tests/native/cross_vendor_once.mojo calls, once per role, each role its own OS process. Verify is started and judged
through that exported C function: every state below is made, called and freed through the exported C entries
(core/verify_run.mojo `_made`, `_run_method`, `_call_function`, `_free_handle`), as every adapter makes them.

THE CASES, in the order of the roles' `case=` index:
  0 THE TRANSFORMER (the first, required case): the model `LanguageModelTrainer` trains (LanguageModelConfig batch 2,
    length 8, d_model 16, 4 heads over 2 key/value heads of width 4, gated MLP of 32, 2 decoder blocks, vocabulary 32:
    token embedding, RMS-normalized grouped-query multi-head attention with rotary positions, residuals, the LM head,
    mean cross-entropy, AdamW; 5,696 parameters, lane NN3's ramp), 4 logical shards, 6 steps of a changing learning rate
    (`_lm_rates`), in two Coordinator sessions: steps 1 .. 3, each worker's checkpoint written after step 3
    (Worker checkpoint_dir / checkpoint_steps), then each worker's trainer restored from its own checkpoint
    (LanguageModelTrainer.from_checkpoint_binary) and steps 4 .. 6 on the session's next port. Each worker is the user's
    path: a Worker over its LanguageModelTrainer(devices=[device]), a BatchFeed of the token batches and a
    LearningRateTable, owning a contiguous block of the shards; its per-step digests are the committed state hashes of
    its drain_events, its final digest cross_vendor.state_hash(trainer=) of the restored trainer. A reference is the
    same model in ONE process on one device with no Coordinator, uninterrupted: per step set_lr then
    train_step(logical_shards * batch rows), then cross_vendor.state_hash(trainer=). The construction is the verify's
    LanguageModelTrainer lanes' (core/schema/verify_lanes.d/G18.json cross_vendor.state_hash.trainer-replica) at a
    shape with more than one block; there is no second model definition. The trainer's cooperative session is GPU
    code (training/cross_vendor_trainer_member.mojo `cross_trainer_open`): on a CPU library every role of this case
    writes its document with the words `not_on_column` and does not run (a rehearsal's compare then reports
    NOT_ON_COLUMN; the real run's compare refuses a worker or reference that did not run).
  1, 2 the core verify's DistributedProgram lanes "distributed.uninterrupted_replay" and
    "distributed.session_two_output", each worker the lane's own calls with a `join` before its fit and a `leave` after
    it; their logical shards and rounds are READ FROM THE LANE (`_joined_words`). They run on every column.

THE ROLES (the mode words, space-separated `key=value`, the first word the role; the words in [ ] are optional):
  coordinator case=C port=N workers=P [host=H] [timeout=S]
  worker case=C port=N worker=I workers=P device=D [address=A] [timeout=S] [gpu=G] [driver=V]
  reference case=C [index=R] [gpu=G] [driver=V]
  compare workers=P placement=<word> [references=R] [cross=vendors|rehearsal] [tamper=yes] [commit=<sha>] [date=<w>]
port: the case's first port (the transformer's second session listens on port + 1: a case takes two ports). host: the
Coordinator's listening address; address: the Coordinator's host as a worker reaches it (127.0.0.1 when not given;
host=any listens on every address; the Coordinator and the workers speak TCP: training/cross_vendor_socket_run.mojo).
timeout: the join's connect, accept and round timeout in seconds (default 120). gpu, driver: the caller's probe of the
machine's GPU model and driver, one word each (spaces as `_`), recorded and never judged: the vendor a role ran on is
its LIBRARY's (the install block's vendor and column, and the vendor word a Worker declares in its hello: both the
compiled vendor, core/member_route_rule.mojo MEMBER_ROUTE_VENDOR). Every role records its span (`start_ms`, `end_ms`:
unix milliseconds of its own machine, CLOCK_REALTIME, for the record) and the Coordinator its rows of every session
(the workers it admitted, their declared vendors, one state per worker per round, and on ITS clock the milliseconds
after each round began at which it received each worker's commit: `received_ms`, `step_ms`). THE COMPARE (on either
machine, with every role's document copied beside its unit document) applies THE VERDICT
(core/multi_gpu_verdict.mojo `xv_verdict`: the anchor, the setup, the refusals, with cross=vendors an NVIDIA GPU and an
AMD GPU and each machine's reference, THE SAME TIME on the Coordinator's one clock (never the two machines' clocks
against each other), every round joined, every per-step and final digest equal). cross=rehearsal (one machine, tools/ops/cross_vendor_once.sh
rehearse) accepts equal vendors and any column and is never a repository record. tamper=yes moves worker 1's final
digest by one hex digit (`xv_tampered`): the compare must then say DIFFER (the rehearsal runs it). A role refused, or a
worker / Coordinator whose run failed, writes its document with the words and then raises (the entry answers 1), so the
driver stops and reaps every other process at once.

PARALLEL PLAN: the roles are separate OS processes on separate machines, started together by the driver (they wait on
each other's sockets); each role runs its case on the calling thread (the core verify's own rule for lanes that make
other states). The compare is one process. Nothing here is on a product path."""
from std.os import mkdir
from std.os.path import isdir
from std.ffi import c_int, external_call
from core.core_verify import verify_lane_find, verify_lane
from core.verify_run import (
    _lane_digest, _made, _run_method, _free_handle, _free_held, _call_function, _ramp_bytes,
)
from core.verify_types import VerifyLane, VerifyCall, VerifyArray
from core.verify_profiles import _install
from core.verify_text import (
    verify_doc_text as _doc_text, verify_read_text as _read_text, verify_text_list as _text_list,
    verify_write_text as _write_text,
)
from core.verify_devices import verify_devices_rewrite
from core.verify_c import verify_c_attribute_values
from core.result_array import ResultArray
from core.member_dtypes import MEMBER_F64, MEMBER_I32, MEMBER_I64
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.member_schema_types import (
    SchemaValue, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_ARRAY,
    SCHEMA_VALUE_ESTIMATOR,
)
from core.native_json_value import (
    JsonDoc, json_add_object, json_add_array, json_add_string, json_add_int, json_add_float, json_put, json_push,
    json_parse, json_member, json_string, json_number_int, json_count, json_item,
)
from core.multi_gpu_verdict import (
    XvRole, XvCoordinator, xv_verdict, xv_failing, xv_tampered,
    XV_CROSS_NONE, XV_CROSS_VENDORS, XV_CROSS_REHEARSAL,
)

comptime MGPU_FORMAT = "mojolearn-cross-vendor-training/1"
#: the largest device index and worker count a run may ask (a sanity bound on the caller's words)
comptime MGPU_MAX_DEVICES = 64
comptime MGPU_MAX_PROCESSES = 8
comptime _WORDS = "mojolearn cross-vendor test: "

#: THE CASES (module note), in the order of the roles' `case=` index; the DistributedProgram cases are verify lanes
#: whose Coordinator's logical shards and rounds are READ FROM THE LANE (`_joined_words`)
comptime _LM_CASE = "cross_vendor.transformer"
comptime _JOINED_LANE = "distributed.uninterrupted_replay"
comptime _JOINED_TWO_OUTPUT_LANE = "distributed.session_two_output"
comptime _LM = 0
#: the ports one case takes from its `port=` (the transformer's two Coordinator sessions)
comptime MGPU_CASE_PORTS = 2
#: the join's connect / accept / round timeout in seconds when the mode names none (`timeout=`: the two machines start
#: at different moments, so the driver gives them longer)
comptime _JOINED_TIMEOUT = 120
comptime _JOINED_MAX_TIMEOUT = 86400
#: the Coordinator's listening host and the workers' address when the mode names none (`host=`, `address=`)
comptime _JOINED_HOST = "127.0.0.1"

#: THE TRANSFORMER CASE (module note): the LanguageModelConfig dimensions, the logical shards, the steps, the step after
#: which every worker writes its checkpoint and the next session continues from it
comptime _LM_BATCH = 2
comptime _LM_LENGTH = 8
comptime _LM_D_MODEL = 16
comptime _LM_HEADS = 4
comptime _LM_KV = 2
comptime _LM_HEAD_DIM = 4
comptime _LM_INTERMEDIATE = 32
comptime _LM_LAYERS = 2
comptime _LM_VOCAB = 32
comptime _LM_SHARDS = 4
comptime _LM_STEPS = 6
comptime _LM_CHECKPOINT = 3
comptime _LM_SCHEDULE = "{\"corpus\": \"mojolearn-cross-vendor\", \"planned_steps\": 6}"

comptime _ROLE_COORDINATOR = "coordinator"
comptime _ROLE_WORKER = "worker"
comptime _ROLE_REFERENCE = "reference"
comptime _ROLE_COMPARE = "compare"
#: the most references a compare reads (one per machine)
comptime _MAX_REFERENCES = 8


# ---------------------------------------------------------------- the lanes


def _int_named(keys: List[String], values: List[SchemaValue], name: String) -> Int:
    for k in range(min(len(keys), len(values))):  # small-loop(one call's values)
        if keys[k] == name and values[k].kind == SCHEMA_VALUE_INT:
            return Int(values[k].integer)
    return 0


def _logical_bound(lane: VerifyLane) -> Int:
    """The lane's logical_shards, 0 when it names none."""
    var bound = _int_named(lane.fit_keys, lane.fit_values, String("logical_shards"))
    for c in range(len(lane.calls)):  # small-loop(the lane's calls)
        var l = _int_named(lane.calls[c].keys, lane.calls[c].values, String("logical_shards"))
        if l > 0:
            bound = l
    return bound


def _joined_words(lane: VerifyLane) raises -> Tuple[Int, Int]:
    """THE JOINED LANE's Coordinator words, read from the lane: (its logical shards, its rounds = epochs x minibatches
    of its first fit on a program state, a minibatch min(rows, batch_size) rows). Refused in words when the fit names no
    epochs, batch_size, rows or logical shards."""
    for c in range(len(lane.calls)):  # small-loop(the lane's calls)
        if lane.calls[c].method == "fit" and lane.calls[c].on_call >= 0:
            var epochs = _int_named(lane.calls[c].keys, lane.calls[c].values, String("epochs"))
            var batch = _int_named(lane.calls[c].keys, lane.calls[c].values, String("batch_size"))
            var rows = 0
            for a in range(len(lane.calls[c].arrays)):  # small-loop(the fit's arrays: inputs and targets)
                if lane.calls[c].arrays[a].key == "arrays" and len(lane.calls[c].arrays[a].shape) > 0:
                    rows = Int(lane.calls[c].arrays[a].shape[0])
            var shards = _logical_bound(lane)
            if epochs < 1 or batch < 1 or rows < 1 or shards < 1:
                raise Error("RuntimeError: " + _WORDS + lane.name + ": its fit names no epochs, batch_size, rows "
                            + "or logical_shards, the joined form's Coordinator words")
            var bs = min(rows, batch)
            return (shards, epochs * ((rows + bs - 1) // bs))
    raise Error("RuntimeError: " + _WORDS + lane.name + " has no fit on a program state to join")


struct _Run(Copyable, Movable):
    """One run's answer: its digest ("" none) and the words of its refusal ("" none)."""
    var digest: String
    var error: String

    def __init__(out self, var digest: String, var error: String):
        self.digest = digest^
        self.error = error^


def _alone(which: Int) -> _Run:
    """Lane `which` in one process on this machine's device 0, never tampered."""
    try:
        var lane = verify_lane(which)
        var zero = List[Int](length=1, fill=0)
        _ = verify_devices_rewrite(lane, zero, zero)
        return _Run(_lane_digest(lane, False, 0), String(""))
    except error:
        return _Run(String(""), String(error))


def _run_node(mut doc: JsonDoc, label: String, count: Int, run: _Run) -> Int:
    var node = json_add_object(doc)
    json_put(doc, node, label, json_add_int(doc, count))
    json_put(doc, node, String("digest"), json_add_string(doc, run.digest))
    if run.error.byte_length() > 0:
        json_put(doc, node, String("error"), json_add_string(doc, run.error))
    return node


def _wall_ms() -> Int:
    """Unix time in milliseconds (CLOCK_REALTIME, clock 0 on Linux and macOS): a role's start and end, for the record.
    Never compared across machines (the same-time rule reads the Coordinator's own receipts: module note). 0 when the
    clock cannot be read (the compare refuses a span of 0). Twice per role and session."""
    var stamp = List[Int64](length=2, fill=Int64(0))  # struct timespec: seconds, nanoseconds (LP64)
    if external_call["clock_gettime", c_int](c_int(0), stamp.unsafe_ptr()) != 0:
        return 0
    var ms = Int(stamp[0]) * 1000 + Int(stamp[1]) // 1_000_000
    _ = len(stamp)  # written through its address above
    return ms


# ---------------------------------------------------------------- values, as a caller hands them


def _int_value(n: Int) -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_INT, Float64(n), Int64(n), String(""))


def _float_value(x: Float64) -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_FLOAT, x, String(""))


def _text_value(text: String) -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_TEXT, 0.0, text.copy())


def _bool_value(flag: Bool) -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_BOOL, 1.0 if flag else 0.0, String(""))


def _state_value(handle: Int) -> SchemaValue:
    """A state this role made, handed over by its handle (MOJOLEARN_VALUE_ESTIMATOR)."""
    var handles: List[Int64] = [Int64(handle)]
    return SchemaValue(SCHEMA_VALUE_ESTIMATOR, handles^, List[String]())


def _numbers_value(values: List[Int]) -> SchemaValue:
    """A list of integers as a NUMBERS tuple (devices, shards, checkpoint_steps: the form the verify lanes give)."""
    var views = List[Float64](capacity=max(len(values), 1))
    for i in range(len(values)):  # small-loop(a few indices)
        views.append(Float64(values[i]))
    return SchemaValue(views^)


def _field_at(kept: List[ResultArray], name: String) -> Int:
    for k in range(len(kept)):  # small-loop(the RESULT's fields: a handful)
        if kept[k].name == name:
            return k
    return -1


def _texts_named(kept: List[ResultArray], name: String) -> List[String]:
    """The values of TEXT field `name` (each NUL-ended), in order; empty when the RESULT has no such field. An empty
    value is dropped (none of the fields read here has one: names, vendors and 64-digit hashes)."""
    var out = List[String]()
    var at = _field_at(kept, name)
    if at < 0:
        return out^
    ref f = kept[at]
    var raw = List[UInt8]()
    for b in range(len(f.data)):  # small-loop(one TEXT field's bytes: a few hundred)
        if f.data[b] == 0:
            if len(raw) > 0:
                out.append(String(StringSlice(unsafe_from_utf8=Span(raw))))
            raw = List[UInt8]()
        else:
            raw.append(f.data[b])
    if len(raw) > 0:
        out.append(String(StringSlice(unsafe_from_utf8=Span(raw))))
    return out^


def _ints_named(kept: List[ResultArray], name: String) -> List[Int]:
    """The int64 elements of field `name` (its rows when it states them), in order; empty when absent or not int64."""
    var out = List[Int]()
    var at = _field_at(kept, name)
    if at < 0 or kept[at].dtype != MEMBER_I64:
        return out^
    ref f = kept[at]
    var n = len(f.data) // 8
    if f.rows > 0:
        n = min(n, f.rows * max(f.cols, 1))
    var words = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(f.data.unsafe_ptr()))
    for i in range(n):  # small-loop(one field's rows: the case's rounds)
        out.append(Int(words[unsafe_offset=i]))
    _ = len(f.data)  # read through `words` above
    return out^


def _floats_named(kept: List[ResultArray], name: String) -> List[Float64]:
    """The float64 elements of field `name` (its rows x cols when it states them), in order; empty when absent or not
    float64."""
    var out = List[Float64]()
    var at = _field_at(kept, name)
    if at < 0 or kept[at].dtype != MEMBER_F64:
        return out^
    ref f = kept[at]
    var n = len(f.data) // 8
    if f.rows > 0:
        n = min(n, f.rows * max(f.cols, 1))
    var words = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(f.data.unsafe_ptr()))
    for i in range(n):  # small-loop(one field's values: the session's rounds x timing marks)
        out.append(words[unsafe_offset=i])
    _ = len(f.data)  # read through `words` above
    return out^


def _text_at(values: List[String], wanted: String) -> Int:
    """The index of `wanted` in `values`, -1 when absent."""
    for i in range(len(values)):  # small-loop(a session's timing marks or names: a few)
        if values[i] == wanted:
            return i
    return -1


def _ms_at(values: List[Float64], at: Int) -> Int:
    """Element `at` of a Coordinator's timing (seconds, rounded to 3 decimals) in whole milliseconds; -1 when there is
    no such element or it is not a finite nonnegative number."""
    if at < 0 or at >= len(values):
        return -1
    var seconds = values[at]
    if not (seconds >= 0.0 and seconds < 1.0e9):
        return -1
    return Int(seconds * 1000.0 + 0.5)


def _text_array(mut doc: JsonDoc, values: List[String]) -> Int:
    var node = json_add_array(doc)
    for i in range(len(values)):  # small-loop(a role's names or digests: a few)
        json_push(doc, node, json_add_string(doc, values[i]))
    return node


def _int_array(mut doc: JsonDoc, values: List[Int]) -> Int:
    var node = json_add_array(doc)
    for i in range(len(values)):  # small-loop(a session's rows: a few)
        json_push(doc, node, json_add_int(doc, values[i]))
    return node


# ---------------------------------------------------------------- THE TRANSFORMER CASE


def _lm_rates() -> List[Float64]:
    """The learning rate of each step, a changing schedule (kept as float32 by the LearningRateTable and by set_lr)."""
    var rates: List[Float64] = [0.01, 0.008, 0.006, 0.004, 0.002, 0.001]
    return rates^


def _lm_tokens() -> List[Int32]:
    """The token batches, int32[steps, logical_shards, batch, length + 1] row-major: token t of row b of shard k of step
    s is (131 s + 37 k + 17 b + 7 t + s k t) mod the vocabulary. Once per role."""
    var width = _LM_LENGTH + 1
    var ids = List[Int32](capacity=_LM_STEPS * _LM_SHARDS * _LM_BATCH * width)
    for s in range(_LM_STEPS):  # small-loop(the case's steps: six)
        for k in range(_LM_SHARDS):  # small-loop(the logical shards: four)
            for b in range(_LM_BATCH):  # small-loop(the rows of one shard: two)
                for t in range(width):  # small-loop(the tokens of one row: nine)
                    ids.append(Int32((s * 131 + k * 37 + b * 17 + t * 7 + s * k * t) % _LM_VOCAB))
    return ids^


def _i32_bytes(ids: List[Int32], start: Int, count: Int) -> List[UInt8]:
    """Elements start .. start + count of `ids` as little-endian int32 bytes (a VerifyArray's)."""
    var bytes = List[UInt8](length=count * 4, fill=UInt8(0))
    var words = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(bytes.unsafe_ptr()))
    for i in range(count):  # small-loop(the case's token ids: 432 at most, once per array)
        words[unsafe_offset=i] = ids[start + i]
    return bytes^


def _lm_shape() raises -> Int:
    """The model's LanguageModelConfig, made through the C construction: its handle."""
    var keys: List[String] = [String("batch"), String("length"), String("d_model"), String("n_heads"), String("n_kv"),
                              String("head_dim"), String("intermediate"), String("n_layers"), String("vocab_size")]
    var dims: List[Int] = [_LM_BATCH, _LM_LENGTH, _LM_D_MODEL, _LM_HEADS, _LM_KV, _LM_HEAD_DIM, _LM_INTERMEDIATE,
                           _LM_LAYERS, _LM_VOCAB]
    var values = List[SchemaValue](capacity=len(dims))
    for i in range(len(dims)):  # small-loop(the nine dimensions)
        values.append(_int_value(dims[i]))
    return _made(String("LanguageModelConfig"), keys, values)


def _lm_parameter_count(shape: Int) raises -> Int:
    """The model's n_total, the shape's attribute read through mojolearn_estimator_attribute as a caller reads it."""
    var data = List[UInt8]()
    var dtype = verify_c_attribute_values(String("LanguageModelConfig"), shape, String("n_total"), data)
    var n = 0
    var at = Int(data.unsafe_ptr())
    if dtype == MEMBER_I64 and len(data) >= 8:
        n = Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=at)[])
    elif dtype == MEMBER_F64 and len(data) >= 8:
        n = Int(MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=at)[])
    _ = len(data)  # read through its address above
    if n < 1:
        raise Error("RuntimeError: " + _WORDS + "the transformer's LanguageModelConfig answered n_total " + String(n))
    return n


def _lm_parameters(n: Int) -> SchemaValue:
    """The model's `n` starting parameters, lane NN3's ramp (core/verify_run.mojo `_ramp_bytes` of array 1: element k
    ((k * 37 + 11) % 17 - 8) / 256, exact in float32, period 17 so no two heads or blocks start alike), as the ARRAY
    vector a caller hands a LanguageModelTrainer. Once per trainer made."""
    var shape: List[Int64] = [Int64(n)]
    var bytes = _ramp_bytes(shape, 1)
    var words = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(bytes.unsafe_ptr()))
    var values = List[Float64](capacity=n)
    for k in range(n):  # small-loop(the model's parameters: 5,696, once per trainer made)
        values.append(Float64(words[unsafe_offset=k]))
    _ = len(bytes)  # read through `words` above
    return SchemaValue(SCHEMA_VALUE_ARRAY, values^, 0, List[String]())


def _lm_trainer(shape: Int, device: Int) raises -> Int:
    """LanguageModelTrainer(parameters, data_schedule=, devices=[device], logical_shards=4, pool_optimizer=False,
    shape=<the case's config>): the verify's trainer-replica construction (G18.json) at the case's shape; its handle."""
    var keys: List[String] = [String("data_schedule"), String("parameters"), String("devices"),
                              String("logical_shards"), String("pool_optimizer"), String("shape")]
    var on: List[Int] = [device]
    var values = List[SchemaValue]()
    values.append(_text_value(String(_LM_SCHEDULE)))
    values.append(_lm_parameters(_lm_parameter_count(shape)))
    values.append(_numbers_value(on))
    values.append(_int_value(_LM_SHARDS))
    values.append(_bool_value(False))
    values.append(_state_value(shape))
    return _made(String("LanguageModelTrainer"), keys, values)


def _lm_restored(path: String, device: Int) raises -> Int:
    """LanguageModelTrainer.from_checkpoint_binary(path, devices=[device], logical_shards=4, pool_optimizer=False): a
    worker's trainer continued from the checkpoint its Worker wrote; its handle."""
    var keys: List[String] = [String("path"), String("devices"), String("logical_shards"), String("pool_optimizer")]
    var on: List[Int] = [device]
    var values = List[SchemaValue]()
    values.append(_text_value(path))
    values.append(_numbers_value(on))
    values.append(_int_value(_LM_SHARDS))
    values.append(_bool_value(False))
    return _made(String("LanguageModelTrainer.from_checkpoint_binary"), keys, values)


def _lm_feed(ids: List[Int32]) raises -> Int:
    """BatchFeed(batches) of every step's and shard's token batch (its fit holds the int32 array: the C form of the
    constructor's data); its handle."""
    var feed = _made(String("BatchFeed"), List[String](), List[SchemaValue]())
    try:
        var shape: List[Int64] = [Int64(_LM_STEPS), Int64(_LM_SHARDS), Int64(_LM_BATCH), Int64(_LM_LENGTH + 1)]
        var arrays = List[VerifyArray]()
        arrays.append(VerifyArray(String("batches"), MEMBER_I32, shape^, _i32_bytes(ids, 0, len(ids))))
        var none = True  # never tampered
        var done = _run_method(feed, String("fit"), List[String](), List[SchemaValue](), arrays, none)
        _free_held(done.made)
    except error:
        _free_handle(feed)
        raise error^
    return feed


def _lm_table() raises -> Int:
    """LearningRateTable(rates, start_step=0) of `_lm_rates`; its handle."""
    var keys: List[String] = [String("rates"), String("start_step")]
    var values = List[SchemaValue]()
    values.append(SchemaValue(_lm_rates()))
    values.append(_int_value(0))
    return _made(String("LearningRateTable"), keys, values)


def _lm_worker(trainer: Int, feed: Int, table: Int, address: String, port: Int, shards: List[Int], worker: Int,
               device: Int, timeout: Float64, checkpoint_dir: String) raises -> Int:
    """Worker(shards=, batches=feed, address='address:port', name='cross-vendor-<worker>', device=, trainer=,
    connect_timeout=, timeout=, lr_for_step=table, hash_scheme='sha256.v1' [, checkpoint_dir=, checkpoint_steps=[3]]):
    the user's mojolearn.cross_vendor Worker, made through the C construction; its handle."""
    var keys = List[String]()
    var values = List[SchemaValue]()
    keys.append(String("shards"))
    values.append(_numbers_value(shards))
    keys.append(String("address"))
    values.append(_text_value(address + ":" + String(port)))
    keys.append(String("name"))
    values.append(_text_value(String("cross-vendor-") + String(worker)))
    keys.append(String("device"))
    values.append(_int_value(device))
    keys.append(String("connect_timeout"))
    values.append(_float_value(timeout))
    keys.append(String("timeout"))
    values.append(_float_value(timeout))
    keys.append(String("hash_scheme"))
    values.append(_text_value(String("sha256.v1")))
    if checkpoint_dir.byte_length() > 0:
        var after: List[Int] = [_LM_CHECKPOINT]
        keys.append(String("checkpoint_dir"))
        values.append(_text_value(checkpoint_dir))
        keys.append(String("checkpoint_steps"))
        values.append(_numbers_value(after))
    keys.append(String("trainer"))
    values.append(_state_value(trainer))
    keys.append(String("batches"))
    values.append(_state_value(feed))
    keys.append(String("lr_for_step"))
    values.append(_state_value(table))
    return _made(String("Worker"), keys, values)


struct _LmRun(Movable):
    """One transformer run's answer: its final digest, its per-step digests and (a worker's) each committed step's
    float32 learning rate as hexadecimal bits."""
    var digest: String
    var steps: List[String]
    var lrs: List[String]

    def __init__(out self):
        self.digest = String("")
        self.steps = List[String]()
        self.lrs = List[String]()


def _state_hash(trainer: Int) raises -> String:
    """cross_vendor.state_hash(trainer=): SHA-256 of the model's parameters, AdamW's m and v and the flags, through
    mojolearn_function_call as a caller calls it."""
    var keys: List[String] = [String("trainer")]
    var values = List[SchemaValue]()
    values.append(_state_value(trainer))
    var none = True  # never tampered
    var done = _call_function(String("cross_vendor.state_hash"), keys, values, List[VerifyArray](), none)
    _free_held(done.made)
    var hashes = _texts_named(done.kept, String("sha256"))
    if len(hashes) != 1:
        raise Error("RuntimeError: " + _WORDS + "cross_vendor.state_hash answered " + String(len(hashes)) + " digests")
    return hashes[0].copy()


def _lm_serve(worker: Int, mut run: _LmRun) raises:
    """The Worker's run (it connects, trains its shards each step, applies the agreed fold, commits; checkpoints when
    asked) and its drain_events: each committed step's state hash and learning rate appended to `run`."""
    var none = True  # never tampered
    var ran = _run_method(worker, String("run"), List[String](), List[SchemaValue](), List[VerifyArray](), none)
    _free_held(ran.made)
    var drained = _run_method(worker, String("drain_events"), List[String](), List[SchemaValue](),
                              List[VerifyArray](), none)
    _free_held(drained.made)
    var states = _texts_named(drained.kept, String("state_sha256"))
    var rates = _texts_named(drained.kept, String("lr_f32_hex"))
    for s in range(len(states)):  # small-loop(the session's committed steps: three)
        run.steps.append(states[s].copy())
    for s in range(len(rates)):  # small-loop(the session's committed steps: three)
        run.lrs.append(rates[s].copy())


def _zfill8(n: Int) -> String:
    var text = String(n)
    while text.byte_length() < 8:  # small-loop(at most eight digits)
        text = String("0") + text
    return text^


def _lm_worker_run(out_path: String, address: String, port: Int, worker: Int, workers: Int, device: Int,
                   timeout: Float64) raises -> _LmRun:
    """Worker `worker` of `workers` of the transformer case on device `device`: session one (steps 1 .. 3, the
    checkpoint written after step 3 into its own directory beside its document) joined to the Coordinator at
    `address`:`port`, then its trainer restored from that checkpoint and session two (steps 4 .. 6) at `port` + 1; every
    state freed, the last made first, on every path."""
    # (beside the role documents and outside their name pattern, record.json.joined*.json, which the driver copies)
    var directory = out_path + ".checkpoints-worker-" + String(worker)
    if not isdir(directory):
        mkdir(directory, 0o700)
    var shards = _owned_shards(worker, workers, _LM_SHARDS)
    var ids = _lm_tokens()
    var held = List[Int]()
    var run = _LmRun()
    try:
        var shape = _lm_shape()
        held.append(shape)
        var trainer = _lm_trainer(shape, device)
        held.append(trainer)
        var feed = _lm_feed(ids)
        held.append(feed)
        var table = _lm_table()
        held.append(table)
        var first = _lm_worker(trainer, feed, table, address, port, shards, worker, device, timeout, directory)
        held.append(first)
        _lm_serve(first, run)
        _ = held.pop()
        _free_handle(first)
        var restored = _lm_restored(directory + "/ckpt_" + _zfill8(_LM_CHECKPOINT) + ".blm", device)
        held.append(restored)
        var second = _lm_worker(restored, feed, table, address, port + 1, shards, worker, device, timeout, String(""))
        held.append(second)
        _lm_serve(second, run)
        _ = held.pop()
        _free_handle(second)
        run.digest = _state_hash(restored)
    except error:
        _free_held(held)
        raise error^
    _free_held(held)
    _ = len(ids)  # the feed's fit copied them
    return run^


def _lm_reference_run(device: Int) raises -> _LmRun:
    """THE ONE-DEVICE, ONE-PROCESS REFERENCE of the transformer case: the same trainer on `device` with no Coordinator
    and no checkpoint, every step uninterrupted: set_lr(the step's rate), train_step(the step's logical_shards * batch
    rows, shard k rows k * batch ..), then its state hash. The final digest is the last step's."""
    var ids = _lm_tokens()
    var rates = _lm_rates()
    var rows = _LM_SHARDS * _LM_BATCH
    var width = _LM_LENGTH + 1
    var held = List[Int]()
    var run = _LmRun()
    try:
        var shape = _lm_shape()
        held.append(shape)
        var trainer = _lm_trainer(shape, device)
        held.append(trainer)
        var none = True  # never tampered
        for s in range(_LM_STEPS):  # driver-loop: over the case's training steps (six)
            var lr_keys: List[String] = [String("lr")]
            var lr_values = List[SchemaValue]()
            lr_values.append(_float_value(rates[s]))
            var rated = _run_method(trainer, String("set_lr"), lr_keys, lr_values, List[VerifyArray](), none)
            _free_held(rated.made)
            var x_shape: List[Int64] = [Int64(rows), Int64(width)]
            var arrays = List[VerifyArray]()
            arrays.append(VerifyArray(String("X"), MEMBER_I32, x_shape^, _i32_bytes(ids, s * rows * width,
                                                                                    rows * width)))
            var stepped = _run_method(trainer, String("train_step"), List[String](), List[SchemaValue](), arrays,
                                      none)
            _free_held(stepped.made)
            run.steps.append(_state_hash(trainer))
        run.digest = run.steps[len(run.steps) - 1].copy()
    except error:
        _free_held(held)
        raise error^
    _free_held(held)
    return run^


def _lm_not_on_column() -> String:
    """The words of every role of the transformer case on a CPU library (module note)."""
    return (String("the transformer case trains LanguageModelTrainer(devices=[...]), whose cooperative session is GPU ")
            + "code (training/cross_vendor_trainer_member.mojo cross_trainer_open): this CPU library has none")


def _lm_kind() -> String:
    return (String("causal transformer language model (LanguageModelTrainer): token embedding, ") + String(_LM_LAYERS)
            + " decoder blocks of RMS-normalized grouped-query multi-head attention (rotary positions) and a gated "
            + "MLP, each with its residual, the LM head, mean cross-entropy")


def _lm_model(mut doc: JsonDoc) -> Int:
    """The record's model block of the transformer case."""
    var node = json_add_object(doc)
    json_put(doc, node, String("kind"), json_add_string(doc, _lm_kind()))
    json_put(doc, node, String("n_layers"), json_add_int(doc, _LM_LAYERS))
    json_put(doc, node, String("n_heads"), json_add_int(doc, _LM_HEADS))
    json_put(doc, node, String("n_kv"), json_add_int(doc, _LM_KV))
    json_put(doc, node, String("head_dim"), json_add_int(doc, _LM_HEAD_DIM))
    json_put(doc, node, String("d_model"), json_add_int(doc, _LM_D_MODEL))
    json_put(doc, node, String("intermediate"), json_add_int(doc, _LM_INTERMEDIATE))
    json_put(doc, node, String("vocab_size"), json_add_int(doc, _LM_VOCAB))
    json_put(doc, node, String("length"), json_add_int(doc, _LM_LENGTH))
    json_put(doc, node, String("batch"), json_add_int(doc, _LM_BATCH))
    json_put(doc, node, String("logical_shards"), json_add_int(doc, _LM_SHARDS))
    json_put(doc, node, String("steps"), json_add_int(doc, _LM_STEPS))
    json_put(doc, node, String("checkpoint_after"), json_add_int(doc, _LM_CHECKPOINT))
    var optimizer = String("AdamW (LanguageModelTrainer's defaults: betas 0.9, 0.999, eps 1e-8, weight decay 0.01)")
    json_put(doc, node, String("optimizer"), json_add_string(doc, optimizer))
    var rates = _lm_rates()
    var listed = json_add_array(doc)
    for s in range(len(rates)):  # small-loop(the case's steps: six)
        json_push(doc, listed, json_add_float(doc, rates[s]))
    json_put(doc, node, String("learning_rates"), listed)
    var start = String("lane NN3's ramp ((k * 37 + 11) % 17 - 8) / 256, float32")
    json_put(doc, node, String("parameters"), json_add_string(doc, start))
    return node


# ---------------------------------------------------------------- THE JOINED FORM (the DistributedProgram cases)


def _shift(index: Int, at: Int) -> Int:
    """An old call index after a call inserted at `at` and another after the old call `at` (the join before the fit, the
    leave after it)."""
    if index < 0 or index < at:
        return index
    if index == at:
        return at + 1
    return index + 2


def _joined(mut lane: VerifyLane, address: String, port: Int, shards: List[Int], worker: Int, timeout: Float64) raises:
    """THE JOINED FORM: a `join(address, shards, name=, connect_timeout=, timeout=)` call before the lane's first fit of a
    DistributedProgram (a fit on an earlier call's state) and a `leave()` after it, on the same state; every call index
    after them shifted. `address` is the Coordinator's host as this worker reaches it."""
    var at = -1
    for c in range(len(lane.calls)):  # small-loop(the lane's calls)
        if lane.calls[c].method == "fit" and lane.calls[c].on_call >= 0:
            at = c
            break
    if at < 0:
        raise Error("RuntimeError: " + _WORDS + lane.name + " has no fit on a program state to join")
    var target = lane.calls[at].on_call
    var join = VerifyCall(String("join"))
    join.on_call = target
    join.keys.append(String("address"))
    join.values.append(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, address + ":" + String(port)))
    var owned = List[Float64](capacity=len(shards))
    for s in range(len(shards)):  # small-loop(the worker's logical shards)
        owned.append(Float64(shards[s]))
    join.keys.append(String("shards"))
    join.values.append(SchemaValue(owned^))
    join.keys.append(String("name"))
    join.values.append(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, String("cross-vendor-") + String(worker)))
    join.keys.append(String("connect_timeout"))
    join.values.append(SchemaValue(SCHEMA_VALUE_FLOAT, timeout, String("")))
    join.keys.append(String("timeout"))
    join.values.append(SchemaValue(SCHEMA_VALUE_FLOAT, timeout, String("")))
    var leave = VerifyCall(String("leave"))
    leave.on_call = target
    var calls = List[VerifyCall](capacity=len(lane.calls) + 2)
    for c in range(len(lane.calls)):  # small-loop(the lane's calls)
        if c == at:
            calls.append(join.copy())
        var call = lane.calls[c].copy()
        call.on_call = _shift(call.on_call, at)
        for r in range(len(call.ref_calls)):  # small-loop(the call's references to products)
            call.ref_calls[r] = _shift(call.ref_calls[r], at)
        calls.append(call^)
        if c == at:
            calls.append(leave.copy())
    lane.calls = calls^
    if lane.digest_call >= 0:
        lane.digest_call = _shift(lane.digest_call, at)
    for r in range(len(lane.ref_calls)):  # small-loop(the lane's references to products)
        lane.ref_calls[r] = _shift(lane.ref_calls[r], at)


def _owned_shards(worker: Int, workers: Int, logical: Int) -> List[Int]:
    """Worker `worker`'s contiguous block of the logical shards (shard s belongs to s * workers // logical), ascending."""
    var out = List[Int]()
    for s in range(logical):  # small-loop(the logical shards)
        if s * workers // logical == worker:
            out.append(s)
    return out^


def _case_names() -> List[String]:
    """The cases, in the order of the roles' `case=` index: the transformer first."""
    var names: List[String] = [String(_LM_CASE), String(_JOINED_LANE), String(_JOINED_TWO_OUTPUT_LANE)]
    return names^


def _case_words(which: Int, name: String) raises -> Tuple[Int, Int]:
    """A case's (logical shards, rounds): the transformer's constants, a DistributedProgram case's read from its lane."""
    if which == _LM:
        return (_LM_SHARDS, _LM_STEPS)
    return _joined_words(verify_lane(verify_lane_find(name)))


def _joined_coordinator(host: String, port: Int, workers: Int, shards: Int, rounds: Int, timeout: Float64) raises -> Int:
    """A Coordinator for `workers` joined workers listening on `host`:`port`, driving its rounds up to `rounds`
    completed steps, made by the core verify's own construction path; its handle."""
    var keys: List[String] = [String("port"), String("workers"), String("logical_shards"), String("steps"),
                              String("host"), String("timeout"), String("accept_timeout")]
    var values = List[SchemaValue]()
    values.append(_int_value(port))
    values.append(_int_value(workers))
    values.append(_int_value(shards))
    values.append(_int_value(rounds))
    values.append(_text_value(host))
    values.append(_float_value(timeout))
    values.append(_float_value(timeout))
    return _made(String("Coordinator"), keys, values)


def _coordinator_session(mut doc: JsonDoc, sessions: Int, host: String, port: Int, workers: Int, shards: Int,
                         steps: Int, timeout: Float64) -> String:
    """ONE COORDINATOR SESSION: a Coordinator on `port` driving up to `steps` completed steps, its `run` (it listens,
    admits the group, folds every round), its rows recorded on a node of `sessions` (the workers it admitted, their
    declared vendors, each round's agreed state and one state per worker) with the session's span; its run's refusal
    ("" none)."""
    var node = json_add_object(doc)
    json_put(doc, node, String("port"), json_add_int(doc, port))
    json_put(doc, node, String("steps"), json_add_int(doc, steps))
    json_put(doc, node, String("start_ms"), json_add_int(doc, _wall_ms()))
    var failure = String("")
    try:
        var coordinator = _joined_coordinator(host, port, workers, shards, steps, timeout)
        try:
            var none = True  # never tampered
            var done = _run_method(coordinator, String("run"), List[String](), List[SchemaValue](),
                                   List[VerifyArray](), none)
            _free_held(done.made)
            var completed = _ints_named(done.kept, String("step"))
            var names = _texts_named(done.kept, String("workers"))
            json_put(doc, node, String("rows"), json_add_int(doc, len(completed)))
            json_put(doc, node, String("completed"), _int_array(doc, completed))
            json_put(doc, node, String("workers"), _text_array(doc, names))
            json_put(doc, node, String("vendors"), _text_array(doc, _texts_named(done.kept, String("vendors"))))
            json_put(doc, node, String("states"), _text_array(doc, _texts_named(done.kept, String("state"))))
            json_put(doc, node, String("worker_states"), _text_array(doc, _texts_named(done.kept,
                                                                                      String("worker_states"))))
            # THE RECEIPTS ON THE COORDINATOR'S CLOCK (the same-time rule, core/multi_gpu_verdict.mojo rule 6): each
            # row's `applied_<name>` timing mark (seconds after the round began at which the Coordinator received that
            # worker's commit) of every admitted worker, as whole milliseconds, rows x workers in the order of
            # `workers` (-1 when the mark is missing), and each row's `step_seconds` (the round's length)
            var marks = _texts_named(done.kept, String("timing_keys"))
            var timing = _floats_named(done.kept, String("timing"))
            var width = len(marks)
            var at_step = _text_at(marks, String("step_seconds"))
            var received = List[Int](capacity=len(completed) * max(len(names), 1))
            var lengths = List[Int](capacity=len(completed))
            for r in range(len(completed)):  # small-loop(the session's rounds: three at most)
                lengths.append(_ms_at(timing, r * width + at_step) if at_step >= 0 else -1)
                for k in range(len(names)):  # small-loop(the admitted workers: two)
                    var at = _text_at(marks, String("applied_") + names[k])
                    received.append(_ms_at(timing, r * width + at) if at >= 0 else -1)
            json_put(doc, node, String("received_ms"), _int_array(doc, received))
            json_put(doc, node, String("step_ms"), _int_array(doc, lengths))
        except run_error:
            failure = String(run_error)
        _free_handle(coordinator)
    except error:
        failure = String("Coordinator: ") + String(error)
    json_put(doc, node, String("end_ms"), json_add_int(doc, _wall_ms()))
    if failure.byte_length() > 0:
        json_put(doc, node, String("error"), json_add_string(doc, failure))
    json_push(doc, sessions, node)
    return failure^


def _worker_digest(k: Int, address: String, port: Int, worker: Int, workers: Int, shards: Int, device: Int,
                   timeout: Float64) raises -> String:
    """Worker `worker` of `workers`: lane `k` on device `device`, joined to the Coordinator at `address`:`port` owning
    its block of the `shards` logical shards; its state() digest."""
    var lane = verify_lane(k)
    var mine = List[Int](length=1, fill=device)
    _ = verify_devices_rewrite(lane, mine, mine)
    _joined(lane, address, port, _owned_shards(worker, workers, shards), worker, timeout)
    return _lane_digest(lane, False, 0)


# ---------------------------------------------------------------- THE ROLES


def _role_path(base: String, which: Int, role: String) -> String:
    """The document of one role of case `which`, beside the unit document `base`."""
    return base + ".joined" + String(which) + "." + role + ".json"


def _mode_text(mode: String, key: String) -> String:
    """The value of the `key=value` word of `mode`; "" when absent."""
    var words = mode.split(" ")
    var prefix = key + "="
    for i in range(len(words)):  # small-loop(the mode's words: a few)
        var word = String(words[i])
        if word.startswith(prefix):
            return word.replace(prefix, "")
    return String("")


def _mode_int(mode: String, key: String, low: Int, high: Int) raises -> Int:
    """The integer `key=` of `mode`, refused in words when absent, not a number or outside low .. high."""
    var text = _mode_text(mode, key)
    var value = 0
    try:
        value = Int(atol(text))
    except:
        raise Error("ValueError: " + _WORDS + "the mode '" + mode + "' needs " + key + "=<integer>")
    if value < low or value > high:
        raise Error("ValueError: " + _WORDS + key + " is " + String(low) + " .. " + String(high) + ", got "
                    + String(value))
    return value


def _mode_int_or(mode: String, key: String, low: Int, high: Int, default: Int) raises -> Int:
    """The integer `key=` of `mode` (`_mode_int`), or `default` when the mode has no such word."""
    if _mode_text(mode, key).byte_length() == 0:
        return default
    return _mode_int(mode, key, low, high)


def _mode_host(mode: String, key: String) -> String:
    """A host word (`host=`, `address=`): 127.0.0.1 when absent, "" (every address) for `any`."""
    var text = _mode_text(mode, key)
    if text.byte_length() == 0:
        return String(_JOINED_HOST)
    if text == "any":
        return String("")
    return text^


def _mode_timeout(mode: String) raises -> Float64:
    """The join's timeout in seconds (`timeout=`), 120 when absent."""
    return Float64(_mode_int_or(mode, String("timeout"), 1, _JOINED_MAX_TIMEOUT, _JOINED_TIMEOUT))


def _mode_port(mode: String) raises -> Int:
    """The case's first port (`port=`): the case takes it and the next (MGPU_CASE_PORTS)."""
    return _mode_int(mode, String("port"), 1, 65536 - MGPU_CASE_PORTS)


def _put_where(mut doc: JsonDoc, root: Int, mode: String) raises:
    """Where a role runs, on its document: the library's install block (its vendor and column) and the caller's GPU
    model and driver words (`gpu=`, `driver=`)."""
    json_put(doc, root, String("install"), _install(doc))
    json_put(doc, root, String("gpu"), json_add_string(doc, _mode_text(mode, String("gpu"))))
    json_put(doc, root, String("driver"), json_add_string(doc, _mode_text(mode, String("driver"))))


def _role_doc(mut doc: JsonDoc, role: String, case_name: String, workers: Int, shards: Int, rounds: Int) -> Int:
    var root = json_add_object(doc)
    json_put(doc, root, String("format"), json_add_string(doc, String(MGPU_FORMAT)))
    json_put(doc, root, String("role"), json_add_string(doc, role))
    json_put(doc, root, String("case"), json_add_string(doc, case_name))
    json_put(doc, root, String("workers"), json_add_int(doc, workers))
    json_put(doc, root, String("logical_shards"), json_add_int(doc, shards))
    json_put(doc, root, String("rounds"), json_add_int(doc, rounds))
    return root


def _put_outcome(mut doc: JsonDoc, root: Int, start: Int, skipped: String, failure: String):
    """A role's span (unix milliseconds, its end read here), its not-on-column words and its refusal, when any."""
    json_put(doc, root, String("start_ms"), json_add_int(doc, start))
    json_put(doc, root, String("end_ms"), json_add_int(doc, _wall_ms()))
    if skipped.byte_length() > 0:
        json_put(doc, root, String("not_on_column"), json_add_string(doc, skipped))
    if failure.byte_length() > 0:
        json_put(doc, root, String("error"), json_add_string(doc, failure))


def _too_many(workers: Int, shards: Int) -> String:
    if workers <= shards:
        return String("")
    return (String("workers=") + String(workers) + " for " + String(shards)
            + " logical shards: every worker owns at least one shard")


def _coordinator_role(out_path: String, mode: String) raises:
    """Role "coordinator": the case's Coordinator on the port the driver chose (the transformer: two sessions, the
    second on port + 1), each session's run (it admits the P workers and folds every round); its document says the
    host, the port, every session's rows and span, and the run's refusal, if any."""
    var names = _case_names()
    var which = _mode_int(mode, String("case"), 0, len(names) - 1)
    var port = _mode_port(mode)
    var workers = _mode_int(mode, String("workers"), 2, MGPU_MAX_PROCESSES)
    var host = _mode_host(mode, String("host"))
    var timeout = _mode_timeout(mode)
    var words = _case_words(which, names[which])
    var start = _wall_ms()
    var doc = JsonDoc()
    var root = _role_doc(doc, String(_ROLE_COORDINATOR), names[which], workers, words[0], words[1])
    json_put(doc, root, String("port"), json_add_int(doc, port))
    json_put(doc, root, String("host"), json_add_string(doc, host))
    var sessions = json_add_array(doc)
    var skipped = String("")
    var failure = _too_many(workers, words[0])
    if failure.byte_length() == 0:
        if which == _LM:
            comptime if MEMBER_ROUTE_COLUMN_HOST:
                skipped = _lm_not_on_column()
            else:
                failure = _coordinator_session(doc, sessions, host, port, workers, words[0], _LM_CHECKPOINT, timeout)
                if failure.byte_length() == 0:
                    failure = _coordinator_session(doc, sessions, host, port + 1, workers, words[0], _LM_STEPS,
                                                   timeout)
        else:
            failure = _coordinator_session(doc, sessions, host, port, workers, words[0], words[1], timeout)
    json_put(doc, root, String("sessions"), sessions)
    _put_outcome(doc, root, start, skipped, failure)
    _write_text(_role_path(out_path, which, String(_ROLE_COORDINATOR)), _doc_text(doc, root))
    if failure.byte_length() > 0:
        raise Error("RuntimeError: " + _WORDS + "coordinator: " + failure)


def _worker_role(out_path: String, mode: String) raises:
    """Role "worker": the case on device `device`, joined to the Coordinator at `address`:`port` owning worker
    `worker`'s block of the logical shards; its document holds its final digest, its per-step digests and learning
    rates (the transformer), its span and where it ran (`_put_where`)."""
    var names = _case_names()
    var which = _mode_int(mode, String("case"), 0, len(names) - 1)
    var port = _mode_port(mode)
    var workers = _mode_int(mode, String("workers"), 2, MGPU_MAX_PROCESSES)
    var worker = _mode_int(mode, String("worker"), 0, workers - 1)
    var device = _mode_int(mode, String("device"), 0, MGPU_MAX_DEVICES - 1)
    var address = _mode_host(mode, String("address"))
    var timeout = _mode_timeout(mode)
    var words = _case_words(which, names[which])
    var start = _wall_ms()
    var doc = JsonDoc()
    var root = _role_doc(doc, String(_ROLE_WORKER), names[which], workers, words[0], words[1])
    json_put(doc, root, String("worker"), json_add_int(doc, worker))
    json_put(doc, root, String("device"), json_add_int(doc, device))
    json_put(doc, root, String("address"), json_add_string(doc, address))
    _put_where(doc, root, mode)
    var skipped = String("")
    var digest = String("")
    var steps = List[String]()
    var lrs = List[String]()
    var failure = _too_many(workers, words[0])
    if failure.byte_length() == 0 and address.byte_length() == 0:
        failure = String("address=any names no host to connect to: give the Coordinator's host")
    if failure.byte_length() == 0:
        if which == _LM:
            comptime if MEMBER_ROUTE_COLUMN_HOST:
                skipped = _lm_not_on_column()
            else:
                try:
                    var run = _lm_worker_run(out_path, address, port, worker, workers, device, timeout)
                    digest = run.digest.copy()
                    steps = run.steps.copy()
                    lrs = run.lrs.copy()
                except error:
                    failure = String(error)
        else:
            try:
                digest = _worker_digest(verify_lane_find(names[which]), address, port, worker, workers, words[0],
                                        device, timeout)
            except error:
                failure = String(error)
    json_put(doc, root, String("digest"), json_add_string(doc, digest))
    json_put(doc, root, String("steps"), _text_array(doc, steps))
    if len(lrs) > 0:
        json_put(doc, root, String("learning_rates_f32"), _text_array(doc, lrs))
    _put_outcome(doc, root, start, skipped, failure)
    _write_text(_role_path(out_path, which, String(_ROLE_WORKER) + "-" + String(worker)), _doc_text(doc, root))
    if failure.byte_length() > 0:
        raise Error("RuntimeError: " + _WORDS + "worker " + String(worker) + ": " + failure)


def _reference_role(out_path: String, mode: String) raises:
    """Role "reference": the case run in ONE process on this machine's device 0 (the transformer: `_lm_reference_run`,
    no Coordinator), its document `reference-<index>` beside the unit document with its final and per-step digests, its
    span and where it ran; the compare holds every worker and every other reference to it."""
    var names = _case_names()
    var which = _mode_int(mode, String("case"), 0, len(names) - 1)
    var index = _mode_int_or(mode, String("index"), 0, _MAX_REFERENCES - 1, 0)
    var words = _case_words(which, names[which])
    var start = _wall_ms()
    var doc = JsonDoc()
    var root = _role_doc(doc, String(_ROLE_REFERENCE), names[which], 1, words[0], words[1])
    json_put(doc, root, String("index"), json_add_int(doc, index))
    json_put(doc, root, String("device"), json_add_int(doc, 0))
    _put_where(doc, root, mode)
    var skipped = String("")
    var failure = String("")
    var digest = String("")
    var steps = List[String]()
    if which == _LM:
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            skipped = _lm_not_on_column()
        else:
            try:
                var run = _lm_reference_run(0)
                digest = run.digest.copy()
                steps = run.steps.copy()
            except error:
                failure = String(error)
    else:
        var alone = _alone(verify_lane_find(names[which]))
        digest = alone.digest.copy()
        failure = alone.error.copy()
    json_put(doc, root, String("digest"), json_add_string(doc, digest))
    json_put(doc, root, String("steps"), _text_array(doc, steps))
    _put_outcome(doc, root, start, skipped, failure)
    _write_text(_role_path(out_path, which, String(_ROLE_REFERENCE) + "-" + String(index)), _doc_text(doc, root))
    if failure.byte_length() > 0:
        raise Error("RuntimeError: " + _WORDS + "reference " + String(index) + ": " + failure)


# ---------------------------------------------------------------- THE COMPARE


def _int_member(doc: JsonDoc, node: Int, name: String) raises -> Int:
    var at = json_member(doc, node, name)
    if at < 0:
        return 0
    return json_number_int(doc, at)


def _strings_member(doc: JsonDoc, node: Int, name: String) -> List[String]:
    var out = List[String]()
    var at = json_member(doc, node, name)
    for i in range(json_count(doc, at)):  # small-loop(a role's digests or names: a few)
        out.append(json_string(doc, json_item(doc, at, i)))
    return out^


def _read_role(path: String, label: String) -> XvRole:
    """A worker's or reference's document as the verdict reads it; a missing or unreadable one is a refusal in words
    (its process failed before writing it or was stopped: its log)."""
    try:
        var doc = JsonDoc()
        var root = json_parse(doc, _text_list(_read_text(path)))
        var got = XvRole(label.copy(), json_string(doc, json_member(doc, root, String("digest"))),
                         json_string(doc, json_member(doc, root, String("error"))))
        got.skipped = json_string(doc, json_member(doc, root, String("not_on_column")))
        var at = json_member(doc, root, String("device"))
        if at >= 0:
            got.device = json_number_int(doc, at)
        var which = json_member(doc, root, String("worker"))
        if which >= 0:
            # the name the worker joined the Coordinator with (`_lm_worker`, `_joined`: cross-vendor-<worker>)
            got.joined_as = String("cross-vendor-") + String(json_number_int(doc, which))
        var install = json_member(doc, root, String("install"))
        got.vendor = json_string(doc, json_member(doc, install, String("vendor")))
        got.column = json_string(doc, json_member(doc, install, String("column")))
        got.gpu = json_string(doc, json_member(doc, root, String("gpu")))
        got.driver = json_string(doc, json_member(doc, root, String("driver")))
        got.start_ms = _int_member(doc, root, String("start_ms"))
        got.end_ms = _int_member(doc, root, String("end_ms"))
        got.steps = _strings_member(doc, root, String("steps"))
        return got^
    except error:
        return XvRole(label.copy(), String(""), String("no readable document ") + path + " (its process failed before "
                      + "writing it or was stopped: its log): " + String(error))


def _ints_member(doc: JsonDoc, node: Int, name: String) raises -> List[Int]:
    var out = List[Int]()
    var at = json_member(doc, node, name)
    for i in range(json_count(doc, at)):  # small-loop(a session's rows or receipts: a few)
        out.append(json_number_int(doc, json_item(doc, at, i)))
    return out^


def _read_coordinator(path: String) -> XvCoordinator:
    """The Coordinator's document as the verdict reads it: its refusal and span, every session's rows summed, the
    sessions whose rows do not hold one state per worker, the workers' names and vendors it admitted (its first
    session's order), every row's state of each worker in that order, and its receipts: a worker's commit received
    inside its round on the Coordinator's clock (0 <= received_ms <= the round's step_ms). A later session that admitted
    other names is said in words (`reading`)."""
    try:
        var doc = JsonDoc()
        var root = json_parse(doc, _text_list(_read_text(path)))
        var got = XvCoordinator(json_string(doc, json_member(doc, root, String("error"))))
        got.skipped = json_string(doc, json_member(doc, root, String("not_on_column")))
        got.start_ms = _int_member(doc, root, String("start_ms"))
        got.end_ms = _int_member(doc, root, String("end_ms"))
        var workers = _int_member(doc, root, String("workers"))
        var sessions = json_member(doc, root, String("sessions"))
        for s in range(json_count(doc, sessions)):  # small-loop(the case's sessions: two at most)
            var node = json_item(doc, sessions, s)
            var rows = _int_member(doc, node, String("rows"))
            got.rounds += rows
            var states = _strings_member(doc, node, String("worker_states"))
            var names = _strings_member(doc, node, String("workers"))
            var received = _ints_member(doc, node, String("received_ms"))
            var lengths = _ints_member(doc, node, String("step_ms"))
            if len(states) != rows * workers or len(names) != workers:
                got.uneven += 1
                continue
            if s == 0:
                got.names = names.copy()
                got.vendors = _strings_member(doc, node, String("vendors"))
            var order = List[Int](capacity=len(got.names))
            for k in range(len(got.names)):  # small-loop(the admitted workers: two)
                var j = _text_at(names, got.names[k])
                if j < 0 and got.reading.byte_length() == 0:
                    got.reading = (String("the Coordinator's session ") + String(s + 1) + " admitted no worker named '"
                                   + got.names[k] + "' of its first session")
                order.append(j)
            for r in range(rows):  # small-loop(the session's rounds: three at most)
                for k in range(len(order)):  # small-loop(the admitted workers: two)
                    var j = order[k]
                    got.states.append(states[r * workers + j].copy() if j >= 0 else String(""))
                    var at = r * workers + j
                    if (j >= 0 and at < len(received) and r < len(lengths) and received[at] >= 0
                            and lengths[r] >= 0 and received[at] <= lengths[r]):
                        got.receipts += 1
        return got^
    except error:
        return XvCoordinator(String("no readable document ") + path + " (its process failed before writing it or "
                             + "was stopped: its log): " + String(error))


def _role_node(mut doc: JsonDoc, role: XvRole) -> Int:
    """One role on the compare's record: its label, digests, refusal, where it ran and its span."""
    var node = json_add_object(doc)
    json_put(doc, node, String("role"), json_add_string(doc, role.label))
    json_put(doc, node, String("digest"), json_add_string(doc, role.digest))
    if len(role.steps) > 0:
        json_put(doc, node, String("steps"), _text_array(doc, role.steps))
    if role.error.byte_length() > 0:
        json_put(doc, node, String("error"), json_add_string(doc, role.error))
    if role.skipped.byte_length() > 0:
        json_put(doc, node, String("not_on_column"), json_add_string(doc, role.skipped))
    if role.joined_as.byte_length() > 0:
        json_put(doc, node, String("joined_as"), json_add_string(doc, role.joined_as))
    json_put(doc, node, String("device"), json_add_int(doc, role.device))
    json_put(doc, node, String("vendor"), json_add_string(doc, role.vendor))
    json_put(doc, node, String("column"), json_add_string(doc, role.column))
    json_put(doc, node, String("gpu"), json_add_string(doc, role.gpu))
    json_put(doc, node, String("driver"), json_add_string(doc, role.driver))
    json_put(doc, node, String("start_ms"), json_add_int(doc, role.start_ms))
    json_put(doc, node, String("end_ms"), json_add_int(doc, role.end_ms))
    return node


def _coordinator_node(mut doc: JsonDoc, got: XvCoordinator) -> Int:
    var node = json_add_object(doc)
    json_put(doc, node, String("rounds"), json_add_int(doc, got.rounds))
    json_put(doc, node, String("workers"), _text_array(doc, got.names))
    json_put(doc, node, String("vendors"), _text_array(doc, got.vendors))
    # the commits received inside their round on the Coordinator's clock (the same-time rule)
    json_put(doc, node, String("receipts"), json_add_int(doc, got.receipts))
    json_put(doc, node, String("start_ms"), json_add_int(doc, got.start_ms))
    json_put(doc, node, String("end_ms"), json_add_int(doc, got.end_ms))
    if got.error.byte_length() > 0:
        json_put(doc, node, String("error"), json_add_string(doc, got.error))
    if got.skipped.byte_length() > 0:
        json_put(doc, node, String("not_on_column"), json_add_string(doc, got.skipped))
    return node


def _compare_case(mut doc: JsonDoc, cases: Int, out_path: String, which: Int, case_name: String, workers: Int,
                  references: Int, cross: Int, tamper: Bool) raises -> Bool:
    """Role "compare", one case: every worker's, every reference's and the Coordinator's documents read, the ANCHOR
    (the transformer: reference 0; a DistributedProgram case: the lane run here in one process), THE VERDICT
    (core/multi_gpu_verdict.mojo `xv_verdict`) written on the case's node; True when the case did not fail."""
    var node = json_add_object(doc)
    json_put(doc, node, String("case"), json_add_string(doc, case_name))
    json_put(doc, node, String("processes"), json_add_int(doc, workers))
    var refs = List[XvRole](capacity=references)
    for r in range(references):  # small-loop(the references' documents: one per machine)
        refs.append(_read_role(_role_path(out_path, which, String(_ROLE_REFERENCE) + "-" + String(r)),
                               String("reference ") + String(r)))
    var anchor = XvRole(String("reference 0"), String(""), String(""))
    if which == _LM:
        json_put(doc, node, String("model"), _lm_model(doc))
        if len(refs) > 0:
            anchor = refs[0].copy()
        else:
            anchor.error = (String("references=0: the transformer case holds every worker to each machine's ")
                            + "one-process reference")
    else:
        var alone = _alone(verify_lane_find(case_name))
        json_put(doc, node, String("one_process"), _run_node(doc, String("processes"), 1, alone))
        anchor = XvRole(String("the compare's one-process run"), alone.digest.copy(), alone.error.copy())
    var words = _case_words(which, case_name)
    json_put(doc, node, String("logical_shards"), json_add_int(doc, words[0]))
    json_put(doc, node, String("rounds"), json_add_int(doc, words[1]))
    var workers_read = List[XvRole](capacity=workers)
    for t in range(workers):  # small-loop(the workers' documents)
        workers_read.append(_read_role(_role_path(out_path, which, String(_ROLE_WORKER) + "-" + String(t)),
                                       String("worker ") + String(t)))
    if tamper and len(workers_read) > 1:
        workers_read[1].digest = xv_tampered(workers_read[1].digest)
        var moved = String("worker 1's final digest, moved by one hex digit")
        json_put(doc, node, String("tampered"), json_add_string(doc, moved))
    var coordinator = _read_coordinator(_role_path(out_path, which, String(_ROLE_COORDINATOR)))
    var setup_error = String("")
    if workers > words[0]:
        setup_error = String("processes=") + String(workers) + " workers for " + String(words[0])
        setup_error += " logical shards: every worker owns at least one shard"
    var verdict = xv_verdict(anchor, setup_error, workers_read, refs, coordinator, cross, words[1])
    var listed = json_add_array(doc)
    for t in range(len(workers_read)):  # small-loop(the workers)
        json_push(doc, listed, _role_node(doc, workers_read[t]))
    json_put(doc, node, String("workers"), listed)
    var listed_refs = json_add_array(doc)
    for r in range(len(refs)):  # small-loop(the references: one per machine)
        json_push(doc, listed_refs, _role_node(doc, refs[r]))
    json_put(doc, node, String("references"), listed_refs)
    json_put(doc, node, String("coordinator"), _coordinator_node(doc, coordinator))
    json_put(doc, node, String("verdict"), json_add_string(doc, verdict.verdict))
    if verdict.why.byte_length() > 0:
        json_put(doc, node, String("why"), json_add_string(doc, verdict.why))
    json_push(doc, cases, node)
    return not xv_failing(verdict.verdict)


def _compare_role(out_path: String, mode: String) raises -> Bool:
    """Role "compare": the record at `out_path` (one case per entry of `_case_names`, the transformer first; its root
    the format, the install block, the form, the processes, the references, the placement, the commit and the date,
    and the status); True when no case failed."""
    var workers = _mode_int(mode, String("workers"), 2, MGPU_MAX_PROCESSES)
    var references = _mode_int_or(mode, String("references"), 0, _MAX_REFERENCES, 0)
    var cross_word = _mode_text(mode, String("cross"))
    var cross = XV_CROSS_NONE
    var form = String("os processes")
    if cross_word == "vendors":
        cross = XV_CROSS_VENDORS
        form = String("cross-vendor")
    elif cross_word == "rehearsal":
        cross = XV_CROSS_REHEARSAL
        form = String("rehearsal")
    elif cross_word.byte_length() > 0:
        raise Error("ValueError: " + _WORDS + "cross= takes the word vendors or rehearsal, got '" + cross_word + "'")
    var tamper_word = _mode_text(mode, String("tamper"))
    if tamper_word.byte_length() > 0 and tamper_word != "yes":
        raise Error("ValueError: " + _WORDS + "tamper= takes the one word yes, got '" + tamper_word + "'")
    var doc = JsonDoc()
    var root = json_add_object(doc)
    json_put(doc, root, String("format"), json_add_string(doc, String(MGPU_FORMAT)))
    json_put(doc, root, String("install"), _install(doc))
    json_put(doc, root, String("form"), json_add_string(doc, form))
    json_put(doc, root, String("processes"), json_add_int(doc, workers))
    json_put(doc, root, String("references"), json_add_int(doc, references))
    json_put(doc, root, String("placement"), json_add_string(doc, _mode_text(mode, String("placement"))))
    json_put(doc, root, String("commit"), json_add_string(doc, _mode_text(mode, String("commit"))))
    json_put(doc, root, String("date"), json_add_string(doc, _mode_text(mode, String("date"))))
    var cases = json_add_array(doc)
    var names = _case_names()
    var ok = True
    for w in range(len(names)):  # small-loop(the cases: three)
        ok = _compare_case(doc, cases, out_path, w, names[w], workers, references, cross, tamper_word == "yes") and ok
    json_put(doc, root, String("cases"), cases)
    json_put(doc, root, String("status"), json_add_string(doc, String("PASS") if ok else String("FAIL")))
    _write_text(out_path, _doc_text(doc, root))
    return ok


def multi_gpu_evidence_role(out_path: String, mode: String) raises -> Bool:
    """The roles (module note): `mode`'s first word is coordinator, worker, reference or compare. True when the role's
    work did not fail (compare: no case DIFFER or REFUSED)."""
    if out_path.byte_length() == 0:
        raise Error("ValueError: " + _WORDS + "the record's path is required")
    var role = String(mode.split(" ")[0])
    if role == _ROLE_COORDINATOR:
        _coordinator_role(out_path, mode)
        return True
    if role == _ROLE_WORKER:
        _worker_role(out_path, mode)
        return True
    if role == _ROLE_REFERENCE:
        _reference_role(out_path, mode)
        return True
    if role == _ROLE_COMPARE:
        return _compare_role(out_path, mode)
    raise Error("ValueError: " + _WORDS + "the mode's first word is coordinator, worker, reference or compare, got '"
                + role + "'")
