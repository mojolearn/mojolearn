# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# oracle-invariant: mojolearn.LanguageModelTrainer
# oracle-invariant: mojolearn.cross_vendor.Worker
# oracle-invariant: mojolearn.models.CausalLM
# oracle-invariant: mojolearn.ops.DistributedProgram
"""THE CROSS-VENDOR TRAINER KINDS OF THE C LIBRARY (lane P1c2, 2026-12-07): core/cross_vendor_trainer_member.mojo's
training cell admission (LanguageModelTrainer(devices=); lane w540-p4: was the class the retired multi-device byte LM trainer class)
and the Worker's commit policy and log line, on the host column (the
cooperative sessions are the GPU byte-LM code's: a GPU column runs them in capi/tests/smoke_p1c2.h), with expectations
independent of the code under test:

  0  a light trainer state (168 parameters, lr 0.001): admitted; the optimizer scalars kept as float32 (lr is
     Float64(Float32(0.001)), not 0.001), the step and shard counts as given; the session not opened (lazy)
  1  the door's refusals in its order and words: Nesterov, logical_shards 0, repeated devices, pool_optimizer on
     model_pool, and the host column's by-design sentence at the first operation that needs the session
  2  expected_commits '[{"step": 2, "losses_f32_hex": ["3f800000", "40000000"], "state": <64 hex>}]': two rows of
     the policy, keys ascending (losses_f32_hex, then state), the loss words joined by "," ; and its refusals
  3  a committed event's log line: the door's JSON (keys sorted, no spaces, null for an absent hash, Python's float
     repr), without `seconds` on a refused row
  4  CausalLM's devices [0, 1, 1] (one device per layer; was the retired layer-placed causal LM class's layer_devices, lane w540-p4) kept as
     given, None placing nothing; a negative index refused in words
  5  DistributedProgram.residency()'s optimizer_ranges: per rank and parameter [first, width], rank-major

FAIL-PROOF EDITS (registered fault arms, tools/identity_lanes/native_faults.checks): the learning rate admitted
doubled (case 0: core/sabotage/p1c2_trainer_lr_double.patch); the expected loss words joined by ";" (case 2:
core/sabotage/p1c2_worker_loss_words.patch); a layer owner one device over (case 4:
transformer/sabotage/p1c2_layer_device_shift.patch); a range's first and width exchanged (case 5:
autograd/sabotage/p1c2_residency_pair.patch). Host column; independent cases across the host's cores.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require, CPU_COLUMN_BUILD
from training.byte_lm_trainer_core import ByteCoreData
from parallel.parallel_byte_native_run import PARALLEL_REPLICA, PARALLEL_MODEL_POOL
from training.cross_vendor_native_run import CrossWorkerState
from training.cross_vendor_trainer_member import (
    cross_trainer_new, cross_trainer_free, cross_trainer, cross_trainer_open, cross_worker_expected,
    cross_worker_log_line,
)

from core.member_schema_types import SchemaValue, SCHEMA_VALUE_NUMBERS, SCHEMA_VALUE_NONE
from core.result_store import ResultArray
from transformer.causal_member import _devices_of, LmCausalSlot
from autograd.distributed_entries import DistributedResidency
from autograd.session_op_admit import SessionSink
from autograd.owned_program_member import _distributed_residency

comptime C_CHECK_CASES = 6


def _light(lr: Float64, nesterov: Int) -> ByteCoreData:
    """The light shape (batch 1, length 4, d_model 4, heads 2, kv 1, head_dim 2, intermediate 4, layers 1, vocab 8:
    168 parameters, 11 tensors), parameters 0.125, zero moments and flags."""
    var shape: List[Int] = [1, 4, 4, 2, 1, 2, 4, 1, 8, 0]
    var data = ByteCoreData(shape^, 168, 11, True, String("light"), 1, True)
    for i in range(168):  # small-loop(the light state's parameters)
        data.parameters[i] = Float32(0.125)
    data.scalars = [lr, 0.9, 0.999, 1e-8, 0.0, 0.0, 0.0, 0.0]
    data.kind = 2
    data.nesterov = nesterov
    data.completed = 3
    return data^


def _refused(error_text: String, want: String) raises:
    require(error_text == want, "refusal\n  got:  " + error_text + "\n  want: " + want)


def _trainer_case() raises:
    var devices: List[Int] = [0]
    var cell = cross_trainer_new(_light(0.001, 0), devices, 2, False, False, PARALLEL_REPLICA)
    var c = cross_trainer(cell)
    var lr = c[].session.scalars[0]
    var meta_lr = c[].meta.scalars[0]
    var completed = c[].session.completed
    var shards = c[].session.logical_shards
    var handle = c[].session.handle
    cross_trainer_free(cell)
    require(lr == Float64(Float32(0.001)), "lr kept as float32: got " + String(lr))
    require(meta_lr == Float64(Float32(0.001)), "the retained config's lr: got " + String(meta_lr))
    require(completed == 3 and shards == 2 and handle == 0, "step / shards / lazy session")


def _refusal_case() raises:
    var devices: List[Int] = [0]
    var said = String("")
    try:
        _ = cross_trainer_new(_light(0.001, 1), devices, 1, False, False, PARALLEL_REPLICA)
    except error:
        said = String(error)
    _refused(said, "ValueError: Byte-LM first profile requires AdamW without Nesterov")
    said = String("")
    try:
        _ = cross_trainer_new(_light(0.001, 0), devices, 0, False, False, PARALLEL_REPLICA)
    except error:
        said = String(error)
    _refused(said, "ValueError: logical_shards outside admitted range")
    var twice: List[Int] = [1, 1]
    said = String("")
    try:
        _ = cross_trainer_new(_light(0.001, 0), twice, 2, False, False, PARALLEL_REPLICA)
    except error:
        said = String(error)
    _refused(said, "ValueError: devices must be distinct nonnegative integer indices")
    said = String("")
    try:
        _ = cross_trainer_new(_light(0.001, 0), devices, 1, True, True, PARALLEL_MODEL_POOL)
    except error:
        said = String(error)
    _refused(said, "ValueError: pool_optimizer applies to schedule='replica' only")
    var cell = cross_trainer_new(_light(0.001, 0), devices, 1, False, False, PARALLEL_REPLICA)
    said = String("")
    try:
        cross_trainer_open(cross_trainer(cell))
    except error:
        said = String(error)
    cross_trainer_free(cell)
    _refused(said, "NotImplementedError: no CPU implementation of the cooperative multi-GPU driver byte_lm_parallel "
             + "yet: its sessions live inside the GPU byte-LM binding, which no host binding restates")


def _expected_case() raises:
    var hex = String("")
    for _ in range(32):  # small-loop(64 hex characters of one digest)
        hex += "ab"
    var w = CrossWorkerState()
    cross_worker_expected(w, "[{\"step\": 2, \"state\": \"" + hex + "\", \"losses_f32_hex\": [\"3f800000\", \"40000000\"]}]")
    require(len(w.expected_step) == 2, "two policy rows: got " + String(len(w.expected_step)))
    require(w.expected_key[0] == "losses_f32_hex" and w.expected_key[1] == "state", "keys ascending")
    require(w.expected_value[0] == "3f800000,40000000", "loss words joined: got " + w.expected_value[0])
    require(w.expected_value[1] == hex and w.expected_step[0] == 2, "the state row")
    var v = CrossWorkerState()
    var said = String("")
    try:
        cross_worker_expected(v, "[{\"step\": 0, \"state\": \"" + hex + "\"}]")
    except error:
        said = String(error)
    _refused(said, "ValueError: cross_vendor: expected commit steps must be unique and positive")
    said = String("")
    try:
        cross_worker_expected(v, "[{\"step\": 1, \"state\": \"xyz\"}]")
    except error:
        said = String(error)
    _refused(said, "ValueError: cross_vendor: expected hashes must have 64 hexadecimal characters")


def _log_case() raises:
    var w = CrossWorkerState()
    w.commit_step = 4
    w.commit_state = String("aa")
    w.commit_state_sha = String("aa")
    w.commit_losses = [0.5, 1.25]
    w.commit_loss_words = [String("3f000000"), String("3fa00000")]
    w.commit_lr_word = String("3a83126f")
    w.commit_hash_seconds = 0.125
    var line = cross_worker_log_line(w, False, String(""), 0.0, String(""), 0.25)
    var got = String(from_utf8=Span(unsafe_ptr=Pointer[UInt8, ImmUntrackedOrigin](unsafe_from_address=Int(line.unsafe_ptr())),
                                    length=len(line)))
    # lane native-fix (2026-12-08): the line named after the String is read from its bytes (freed at its last named
    # use, the got text was garbled at de88929710)
    _ = len(line)
    var want =String("{\"gradient_sha256\":null,\"hash_scheme\":\"sha256.v1\",\"hash_seconds\":0.125,\"losses\":[0.5,1.25],")
    want += "\"losses_f32_hex\":[\"3f000000\",\"3fa00000\"],\"lr_f32_hex\":\"3a83126f\",\"seconds\":0.25,\"state\":\"aa\","
    want += "\"state_sha256\":\"aa\",\"step\":4,\"total_sha256\":null}\n"
    require(got == want, "the event's log line\n  got:  " + got + "  want: " + want)
    w.commit_mismatch = String("state")
    line = cross_worker_log_line(w, False, String(""), 0.0, String(""), 0.25)
    got = String(from_utf8=Span(unsafe_ptr=Pointer[UInt8, ImmUntrackedOrigin](unsafe_from_address=Int(line.unsafe_ptr())),
                                length=len(line)))
    _ = len(line)
    require(got.find("\"seconds\"") < 0 and got.startswith("{\"expected_mismatch\":\"state\","), "a refused row: " + got)


def _layer_case() raises:
    # lane w540-p4 (NO_DUPLICATES P4): the retired layer-placed causal LM class's layer_devices is CausalLM's devices (transformer/causal_member
    # .mojo `_devices_of`: the list kept on the state for the placement, None placing nothing)
    var v = SchemaValue(SCHEMA_VALUE_NUMBERS, 0.0, String(""))
    v.numbers = [0.0, 1.0, 1.0]
    var slot = LmCausalSlot()
    _devices_of(v, slot)
    ref got = slot.layer_devices
    require(slot.parallel and len(got) == 3 and got[0] == 0 and got[1] == 1 and got[2] == 1, "devices kept as given")
    var none = LmCausalSlot()
    _devices_of(SchemaValue(SCHEMA_VALUE_NONE, 0.0, String("")), none)
    require(not none.parallel and len(none.layer_devices) == 0, "devices=None places nothing")
    var bad = SchemaValue(SCHEMA_VALUE_NUMBERS, 0.0, String(""))
    bad.numbers = [0.0, -1.0]
    var said = String("")
    try:
        var refused = LmCausalSlot()
        _devices_of(bad, refused)
    except error:
        said = String(error)
    _refused(said, "ValueError: devices requires one nonnegative device index per layer")


def _residency_case() raises:
    var r = DistributedResidency()
    r.devices = [0, 1]
    r.owned = [3, 2]
    r.first = [0, 7, 3, 9]
    r.width = [3, 2, 0, 2]
    r.n_params = 2
    r.logical_shards = 4
    var results = List[ResultArray]()
    var sink = SessionSink(0, 0, 0, 0, 0, Int(UnsafePointer(to=results)))
    _distributed_residency(r, sink)
    var found = False
    for i in range(len(results)):  # small-loop(the residency's fields)
        if results[i].name == "optimizer_ranges":
            found = True
            var words = UnsafePointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(results[i].data.unsafe_ptr()))
            var want: List[Int64] = [0, 3, 7, 2, 3, 0, 9, 2]
            for k in range(8):  # small-loop(four [first, width] pairs)
                require(words[k] == want[k], "optimizer_ranges word " + String(k) + ": got " + String(words[k]))
    require(found, "optimizer_ranges field")
    _ = results^  # (lane cxc-checks, 2026-12-11) words reads a field's data after the list's last named use


def run_case(which: Int) raises:
    if which == 0:
        _trainer_case()
    elif which == 1:
        _refusal_case()
    elif which == 2:
        _expected_case()
    elif which == 3:
        _log_case()
    elif which == 4:
        _layer_case()
    else:
        _residency_case()


def test_cross_vendor_trainer_c() raises:
    comptime if CPU_COLUMN_BUILD:
        def task(unit: Int) raises:
            run_case(unit)

        check_cases("cross_vendor_trainer_c_check", C_CHECK_CASES, task)


def main() raises:
    var suite = TestSuite()
    suite.test[test_cross_vendor_trainer_c]()
    suite^.run()
