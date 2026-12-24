# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A NEURAL NETWORK'S PREDICTION OF AN X THAT IS A SLOT OF THE DEVICE (lane w833; core/member_device_io.mojo
`MemberHanded`, core/seq_member_rows.mojo `member_rows_open`, sequence/seq_member_store.mojo XP_DEV_ADOPT). The weights are
GIVEN (the member's own IMPORT of its parameter blocks into a state fitted for its layout), so no answer here depends on a
training: every expected number is worked by hand below.

  case 0  MLPRegressor, two identity units: h = (x, x + 1), prediction 2 h0 + h1 + 3 = 3 x + 4; x = 2, -1, 0 answers
          10, 1, 4 exactly.
  case 1  CNNClassifier, one 1 x 1 convolution (weight 1, bias 0) and the ReLU, the head's rows 0 and 1 without bias: the
          logits are (0, max(x, 0)), so predict_proba of x = ln 3, 0 is (1/4, 3/4), (1/2, 1/2).

Each case asks the host rows on every column and, on a GPU column, the same rows from a hand-off slot
(`member_handoff_input`), as model_selection/inspection_run.mojo hands them: the same bits.

Fail-proof: `into.enqueue_fill` of zeros after the copy in sequence/seq_member_store.mojo XP_DEV_ADOPT (arm
w833-slot-adopted-zero): 4, 4, 4 and (1/2, 1/2) twice on a GPU column.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases_serial, require
from checks.native_tests.parity_b_common import Kw, f64s, pb_call, pb_fit, pb_fit_codes, pb_free, pb_new
from core.member_abi import (
    MemberCall, MemberMatrix, member_call, MEMBER_BLOCK_FAMILY, MEMBER_IMPORT_DONE, MEMBER_OP_IMPORT,
    MEMBER_OP_PREDICT, MEMBER_OP_PREDICT_PROBA,
)
from core.member_device_io import member_device_x, member_handoff_free, member_handoff_input, member_handoff_route
from core.member_host_door import member_host_call_result
from core.member_schema_types import SchemaValue
from core.member_state_table import member_state_find
from core.result_store import ResultArray


def _give(handle: Int, block: Int, words: List[Float32], done: Bool) raises:
    """One parameter block of the fitted state `handle` replaced by `words` (the member's IMPORT)."""
    var entry = member_state_find(handle)
    var call = MemberCall(entry[].plan.route, entry[].state)
    call.block = block
    call.flags = MEMBER_IMPORT_DONE if done else 0
    call.x = MemberMatrix(Int(words.unsafe_ptr()), 1, len(words))
    _ = member_call(entry[].plan.member, MEMBER_OP_IMPORT, call)
    _ = len(words)  # copied by the import above


def _near(got: List[Float64], want: List[Float64], slack: Float64, what: String) raises:
    require(len(got) == len(want), what + ": " + String(len(got)) + " values for " + String(len(want)))
    for i in range(len(want)):  # small-loop(a case's values)
        require(abs(got[i] - want[i]) <= slack, what + " [" + String(i) + "]: " + String(got[i]) + " for "
                + String(want[i]))


def _both(handle: Int, method: String, operation: Int, x: List[Float32], want: List[Float64], slack: Float64) raises:
    """The one-column rows `x` predicted from host words and, on a GPU column, from a slot: `want`, the same bits."""
    var host = f64s(pb_call(handle, method, x, len(x), 1)[0])
    _near(host, want, slack, method + " of host rows")
    var entry = member_state_find(handle)
    if not member_handoff_route(entry[].plan.route):
        return
    require(member_device_x(entry[].record.mask, operation), method + " takes no slot on a GPU column")
    var slot = member_handoff_input(entry[].plan.route, Int(x.unsafe_ptr()), len(x), 1)
    var kept = List[ResultArray]()
    try:
        var call = MemberCall(entry[].plan.route, entry[].state)
        call.x = slot.view()
        call.flags = 0
        member_host_call_result(entry[].plan, entry[].record, operation, call, List[String](), List[SchemaValue](), kept)
    finally:
        member_handoff_free(slot)
    _ = len(x)  # read by the upload above
    var handed = f64s(kept[0])
    _near(handed, want, slack, method + " of a slot")
    for i in range(len(host)):  # small-loop(a case's values)
        require(handed[i] == host[i], method + " of a slot differs from host rows at " + String(i))


def _mlp() raises:
    var kw = Kw()
    kw.put_numbers(String("hidden_layer_sizes"), [2.0])
    kw.put_text(String("activation"), String("identity"))
    kw.put_int(String("max_iter"), 1)
    kw.put_int(String("random_state"), 0)
    var net = pb_new(String("MLPRegressor"), kw)
    try:
        var x: List[Float32] = [0.0, 1.0]
        var y: List[Float32] = [0.0, 1.0]
        pb_fit(net, x, 2, 1, y)
        # the flat parameter block: the first layer's weights (1 x 2) and biases, the second's (2 x 1) and bias
        var weights: List[Float32] = [1.0, 1.0, 0.0, 1.0, 2.0, 1.0, 3.0]
        _give(net, MEMBER_BLOCK_FAMILY, weights, True)
        var asked: List[Float32] = [2.0, -1.0, 0.0]
        var want: List[Float64] = [10.0, 1.0, 4.0]
        _both(net, String("predict"), MEMBER_OP_PREDICT, asked, want, 0.0)
    finally:
        pb_free(net)


def _cnn() raises:
    var kw = Kw()
    kw.put_numbers(String("input_shape"), [1.0, 1.0, 1.0])
    kw.put_numbers(String("conv_channels"), [1.0])
    kw.put_int(String("kernel_size"), 1)
    kw.put_int(String("pool_size"), 1)
    kw.put_int(String("max_iter"), 1)
    kw.put_int(String("random_state"), 0)
    var net = pb_new(String("CNNClassifier"), kw)
    try:
        var x: List[Float32] = [0.0, 1.0]
        var codes: List[Int32] = [0, 1]
        pb_fit_codes(net, x, 2, 1, codes, 2)
        # the learned arrays in descriptor order: the convolution's weight and bias, the head's weight (2 x 1) and bias
        var one: List[Float32] = [1.0]
        var none: List[Float32] = [0.0]
        var head: List[Float32] = [0.0, 1.0]
        var still: List[Float32] = [0.0, 0.0]
        _give(net, MEMBER_BLOCK_FAMILY + 2, one, False)
        _give(net, MEMBER_BLOCK_FAMILY + 3, none, False)
        _give(net, MEMBER_BLOCK_FAMILY + 4, head, False)
        _give(net, MEMBER_BLOCK_FAMILY + 5, still, True)
        var asked: List[Float32] = [1.0986123, 0.0]
        var want: List[Float64] = [0.25, 0.75, 0.5, 0.5]
        _both(net, String("predict_proba"), MEMBER_OP_PREDICT_PROBA, asked, want, 1e-6)
    finally:
        pb_free(net)


def handed_case(which: Int) raises:
    if which == 0:
        _mlp()
    else:
        _cnn()


def test_networks_read_a_slot() raises:
    check_cases_serial("a network's prediction of a slot", 2, handed_case)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
