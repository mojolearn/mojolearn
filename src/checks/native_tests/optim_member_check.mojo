# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The NN_OPTIM member (lane nn2b2, 2026-12-07; training/optim_member.mojo) driven as the C library drives it, on the
CPU column: NEW with the schema's words, then the admit methods (bind_params, step) with the C caller's array block
(the caller's float32 arrays, written IN PLACE), and the import entry's shapes reading (autograd/import_entry_nn2b2.mojo).

test_sgd_step_in_place: SGD(lr=0.5): p = [1, 2, -1, 0.5], g = [0.5, -1, 0.25, 2] -> p - 0.5 g = [0.75, 2.5, -1.125,
  -0.5] exactly (powers of two), written into the caller's p.
test_lion_step_in_place: Lion(lr=0.25, betas (0.9, 0.99), weight_decay 0): the first step's direction is sign(g)
  (the momentum starts at 0): p - 0.25 sign(g) = [0.75, 2.25, -1.25, 0.25] exactly.
test_import_shapes: import_model's shapes {"x": (8, 3), "y.z": (2,)} flattened ('<name>.<axis>' keys, the axis after
  the LAST dot) back into names [x, y.z] and dims [2, 8, 3, 1, 2].

Fault injection (tools/identity_lanes/native_faults.checks, lane nn2b2's arms): training/sabotage/
nn2b2_optim_lr_word.patch doubles SGD's rate at construction (test_sgd_step_in_place FAILS); training/sabotage/
nn2b2_seq_step_lr.patch doubles the sequence optimizers' step rate (test_lion_step_in_place FAILS);
autograd/sabotage/nn2b2_import_shape_axis.patch adds one to every shapes dimension (test_import_shapes FAILS);
training/sabotage/nn2b2_from_config_peak.patch doubles from_config's peak_lr (test_from_config_words FAILS);
autograd/sabotage/nn2b2_pgseq_layer_shift.patch names the next layer in every compile group (test_compile_groups_decode
FAILS).
test_from_config_words: WarmupLinearLR.from_config's NEW words from a config DICT (training/schedule_schema.mojo).
test_compile_groups_decode: Sequential.compile's stored groups decoded (autograd/sequential_compile_admit.mojo).
Serial by nature: three tiny calls.
"""
from std.memory import UnsafePointer
from std.testing import TestSuite, assert_true, assert_equal
from core.device_route import DeviceRoute, DEVICE_CPU
from core.member_abi import (
    MemberCall, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_PREDICT, MEMBER_FAMILY_QUERY, MEMBER_VALUES_GIVEN, MEMBER_F32,
)
from core.member_schema_types import SchemaValue, SchemaEstimator, SCHEMA_VALUE_NONE, SCHEMA_VALUE_DICT
from training.optim_member import _optim_member, Q_BIND, Q_STEP, OPTIM_SGD, OPTIM_LION
from training.schedule_schema import schedule_from_config_hook
from autograd.import_entry_nn2b2 import _shapes
from autograd.sequential_compile_words import SEQ_COMPILE_WORDS, seq_compile_groups_decode  # lane untangle3: the leaf


def _call_address(mut call: MemberCall) -> Int:
    return Int(UnsafePointer(to=call))


def _make(kind: Int, var words: List[Float64]) raises -> Int:
    """NEW with the schema's words (word 0 the kind): the member state."""
    words[0] = Float64(kind)
    var call = MemberCall(DeviceRoute(DEVICE_CPU))
    call.params = Int(words.unsafe_ptr())
    call.param_count = len(words)
    _ = _optim_member(MEMBER_OP_NEW, _call_address(call))
    _ = words^
    return call.state


def _admit(state: Int, query: Int, arrays: List[Int], count: Int, n: Int) raises:
    """An admit method with `count` float32 rank-1 arrays of n each (the C array block), its finals all None."""
    var finals = List[SchemaValue]()
    finals.append(SchemaValue(SCHEMA_VALUE_NONE, 0.0, String("")))
    var ranks = List[Int64](length=count, fill=Int64(1))
    var extent = List[Int64](length=1, fill=Int64(n))
    var shapes = List[Int](length=count, fill=Int(extent.unsafe_ptr()))
    var dtypes = List[Int64](length=count, fill=Int64(MEMBER_F32))
    var call = MemberCall(DeviceRoute(DEVICE_CPU), state)
    call.flags = MEMBER_FAMILY_QUERY | MEMBER_VALUES_GIVEN
    call.block = query
    call.values = Int(finals.unsafe_ptr())
    call.value_count = len(finals)
    call.arrays = Int(arrays.unsafe_ptr())
    call.array_count = count
    call.array_ranks = Int(ranks.unsafe_ptr())
    call.array_shapes = Int(shapes.unsafe_ptr())
    call.array_dtypes = Int(dtypes.unsafe_ptr())
    _ = _optim_member(MEMBER_OP_PREDICT, _call_address(call))
    # lane native-fix (2026-12-08): the call named after the member reads it by address (its last named use was
    # `_call_address(call)`, so its storage ended before the member read the state word: 'NotFittedError: this
    # member state was released or never created' at de88929710, test_sgd_step_in_place / test_lion_step_in_place)
    _ = call.state
    _ = finals^
    _ = ranks^
    _ = extent^
    _ = shapes^
    _ = dtypes^


def _free(state: Int) raises:
    var call = MemberCall(DeviceRoute(DEVICE_CPU), state)
    _ = _optim_member(MEMBER_OP_FREE, _call_address(call))
    _ = call.state  # lane native-fix: named after the member reads it by address


def _run(kind: Int, var words: List[Float64]) raises -> List[Float32]:
    var p: List[Float32] = [1.0, 2.0, -1.0, 0.5]
    var g: List[Float32] = [0.5, -1.0, 0.25, 2.0]
    var state = _make(kind, words^)
    var bind: List[Int] = [Int(p.unsafe_ptr())]
    _admit(state, Q_BIND, bind, 1, 4)
    var step: List[Int] = [Int(p.unsafe_ptr()), Int(g.unsafe_ptr())]
    _admit(state, Q_STEP, step, 2, 4)
    _free(state)
    _ = g^
    return p^


def test_sgd_step_in_place() raises:
    # SGD words: [kind, lr, momentum, dampening, weight_decay, nesterov, accumulation, maximize, resident, schedule x5]
    var words: List[Float64] = [0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    var p = _run(OPTIM_SGD, words^)
    assert_true(p[0] == 0.75 and p[1] == 2.5 and p[2] == -1.125 and p[3] == -0.5,
                "SGD(lr=0.5).step: p is not p - 0.5 g")


def test_lion_step_in_place() raises:
    # Lion words: [kind, lr, beta1, beta2, weight_decay]
    var words: List[Float64] = [0.0, 0.25, 0.9, 0.99, 0.0]
    var p = _run(OPTIM_LION, words^)
    assert_true(p[0] == 0.75 and p[1] == 2.25 and p[2] == -1.25 and p[3] == 0.25,
                "Lion(lr=0.25).step: p is not p - 0.25 sign(g)")


def test_import_shapes() raises:
    var values: List[Float64] = [8.0, 3.0, 2.0]
    var keys = String("x.0\x1fx.1\x1fy.z.0")
    var names = List[String]()
    var dims = List[Int]()
    _shapes(Int(values.unsafe_ptr()), Int(keys.unsafe_ptr()), keys.byte_length(), 3, names, dims)
    assert_equal(len(names), 2)
    assert_true(names[0] == "x" and names[1] == "y.z", "import_model shapes: names")
    assert_true(len(dims) == 5 and dims[0] == 2 and dims[1] == 8 and dims[2] == 3 and dims[3] == 1 and dims[4] == 2,
                "import_model shapes: dims are not [2, 8, 3, 1, 2]")
    _ = values^
    _ = keys^


def test_from_config_words() raises:
    """WarmupLinearLR.from_config({'kind': 'linear', 'peak_lr': 0.5, 'warmup_steps': 2, 'total_steps': 6,
    'min_lr': 0.0}): the NEW words [4, 0.5, 2, 6, 1, 0] (training/schedule_schema.mojo)."""
    var cfg = SchemaValue(SCHEMA_VALUE_DICT, 0.0, String(""))
    cfg.keys = ["kind", "peak_lr", "warmup_steps", "total_steps", "min_lr"]
    cfg.numbers = [_nan(), 0.5, 2.0, 6.0, 0.0]
    cfg.texts = ["linear", "", "", "", ""]
    var finals = List[SchemaValue]()
    finals.append(cfg^)
    var e = SchemaEstimator(String("WarmupLinearLR.from_config"), 67, 4, 6)
    var words = List[Float64]()
    schedule_from_config_hook(e, 0, finals, words, True)
    assert_true(len(words) == 6 and words[0] == 4.0 and words[1] == 0.5 and words[2] == 2.0 and words[3] == 6.0
                and words[4] == 1.0 and words[5] == 0.0, "from_config: the NEW words differ")


def test_compile_groups_decode() raises:
    """compile(param_groups=[{'layers': [2], ...}]) stored after the 32 compile words: one group of layer 2, no names,
    no suffixes, its 8 PGSEQ words and the default group's (autograd/sequential_compile_admit.mojo)."""
    var w = List[Float64](length=SEQ_COMPILE_WORDS, fill=0.0)
    var tail: List[Float64] = [1.0, 1.0, 1.0, 2.0, 0.0, 0.0, 16.0]
    for k in range(len(tail)):
        w.append(tail[k])
    for k in range(16):
        w.append(Float64(k))
    var layers = List[List[Int]]()
    var names = List[List[String]]()
    var no_decay = List[String]()
    var pg = List[Float64]()
    seq_compile_groups_decode(w, layers, names, no_decay, pg)
    assert_true(len(layers) == 1 and len(layers[0]) == 1 and layers[0][0] == 2, "compile groups: layers are not [[2]]")
    assert_true(len(names) == 1 and len(names[0]) == 0 and len(no_decay) == 0 and len(pg) == 16,
                "compile groups: names, suffixes or words differ")


def _nan() -> Float64:
    var zero = Float64(0.0)
    return zero / zero


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
