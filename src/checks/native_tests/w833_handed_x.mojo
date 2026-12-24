# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A MODEL'S PREDICTION OF AN X THAT IS A SLOT OF THE DEVICE (lanes w833, w839; core/member_device_io.mojo
`MemberHanded`, core/seq_member_rows.mojo `member_rows_open`, sequence/seq_member_store.mojo XP_DEV_ADOPT). The weights are
GIVEN (the member's own IMPORT of its parameter blocks into a state fitted for its layout), so no answer here depends on a
training: every expected number is worked by hand below.

  case 0  MLPRegressor, two identity units: h = (x, x + 1), prediction 2 h0 + h1 + 3 = 3 x + 4; x = 2, -1, 0 answers
          10, 1, 4 exactly.
  case 1  CNNClassifier, one 1 x 1 convolution (weight 1, bias 0) and the ReLU, the head's rows 0 and 1 without bias: the
          logits are (0, max(x, 0)), so predict_proba of x = ln 3, 0 is (1/4, 3/4), (1/2, 1/2).
  case 2  NonlinearMixedEffects (lane w839: nlme/records_device.mojo builds the records of a slot's ID and TIME), V = 10
          and CL = 10 ln 2 fixed, so an amount halves every hour: a bolus of 100 is 10, 5, 2.5 at 0, 1, 2 h; an infusion of
          100 over one hour 0, (100 / CL)(1 - 1/2) = 7.2134752 and half of that, 3.6067376. The dose records reach a slot's
          prediction here alone: the inspection functions pass none (every prediction without a dose is 0). Its
          records are out of order, so a build that did not sort them answers other values. Then the refusals.

Each case asks the host rows on every column and, on a GPU column, the same rows from a hand-off slot
(`member_handoff_input`), as model_selection/inspection_run.mojo hands them: the same bits.

Fail-proof: zeros written over the copy in sequence/seq_member_store.mojo XP_DEV_ADOPT (arm w833-slot-adopted-zero):
4, 4, 4 and (1/2, 1/2) twice on a GPU column; zeros over the copy in core/fold_x_device.mojo `fold_x_fill` (arm
w833-slot-x-zero): one subject whose doses all fall at 0 on a GPU column.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases_serial, require
from checks.native_tests.parity_b_common import (
    Kw, f64s, pb_call_kw, pb_fit, pb_fit_codes, pb_fit_kw, pb_free, pb_new,
)
from core.member_abi import (
    MemberCall, MemberMatrix, member_call, MEMBER_BLOCK_FAMILY, MEMBER_IMPORT_DONE, MEMBER_OP_IMPORT,
    MEMBER_OP_PREDICT, MEMBER_OP_PREDICT_PROBA,
)
from core.member_device_io import member_device_x, member_handoff_free, member_handoff_input, member_handoff_route
from core.member_host_door import member_host_call_result
from core.nan_canon import nan_f32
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


def _handed(handle: Int, method: String, operation: Int, x: List[Float32], cols: Int, kw: Kw) raises -> List[Float64]:
    """The rows `x` predicted from a slot of the device (GPU columns only)."""
    var entry = member_state_find(handle)
    require(member_device_x(entry[].record.mask, operation), method + " takes no slot on a GPU column")
    var slot = member_handoff_input(entry[].plan.route, Int(x.unsafe_ptr()), len(x) // cols, cols)
    var kept = List[ResultArray]()
    try:
        var call = MemberCall(entry[].plan.route, entry[].state)
        call.x = slot.view()
        call.flags = 0
        member_host_call_result(entry[].plan, entry[].record, operation, call, kw.keys, kw.values, kept)
    finally:
        member_handoff_free(slot)
    _ = len(x)  # read by the upload above
    return f64s(kept[0])


def _on_gpu(handle: Int) raises -> Bool:
    return member_handoff_route(member_state_find(handle)[].plan.route)


def _both(handle: Int, method: String, operation: Int, x: List[Float32], cols: Int, kw: Kw, want: List[Float64],
          slack: Float64) raises:
    """The rows `x` predicted from host words and, on a GPU column, from a slot: `want`, the same bits."""
    var host = f64s(pb_call_kw(handle, method, x, len(x) // cols, cols, kw)[0])
    _near(host, want, slack, method + " of host rows")
    if not _on_gpu(handle):
        return
    var handed = _handed(handle, method, operation, x, cols, kw)
    _near(handed, want, slack, method + " of a slot")
    for i in range(len(host)):  # small-loop(a case's values)
        require(handed[i] == host[i], method + " of a slot differs from host rows at " + String(i))


def _refused(handle: Int, x: List[Float32], cols: Int, kw: Kw, want: String) raises:
    """predict refuses `x` in one text, from host words and, on a GPU column, from a slot; it holds `want`."""
    var host = String("")
    try:
        _ = pb_call_kw(handle, String("predict"), x, len(x) // cols, cols, kw)
    except error:
        host = String(error)
    require(host.find(want) >= 0, "host rows: '" + host + "' for '" + want + "'")
    if not _on_gpu(handle):
        return
    var handed = String("")
    try:
        _ = _handed(handle, String("predict"), MEMBER_OP_PREDICT, x, cols, kw)
    except error:
        handed = String(error)
    require(handed == host, "a slot: '" + handed + "' for '" + host + "'")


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
        _both(net, String("predict"), MEMBER_OP_PREDICT, asked, 1, Kw(), want, 0.0)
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
        _both(net, String("predict_proba"), MEMBER_OP_PREDICT_PROBA, asked, 1, Kw(), want, 1e-6)
    finally:
        pb_free(net)


def _nlme() raises:
    var kw = Kw()
    kw.put_text(String("model"), String("one_compartment"))
    kw.put_text(String("method"), String("fo"))
    kw.put_numbers(String("theta"), [6.931471805599453, 10.0])
    kw.put_numbers(String("omega"), [0.01])
    kw.put_numbers(String("sigma"), [0.5])
    kw.put_text(String("eta"), String("CL"))
    kw.put_text(String("error"), String("additive"))
    kw.put_int(String("max_iter"), 50)
    kw.put_bool(String("covariance"), False)
    kw.put_numbers(String("theta_fixed"), [1.0, 1.0])
    kw.put_bool(String("omega_fixed"), True)
    var model = pb_new(String("NonlinearMixedEffects"), kw)
    try:
        # identity.judged.nonlinear-mixed-effects' records: four subjects, a dose of 100 at 0, an observation at 1
        var x: List[Float32] = [1.0, 0.0, 1.0, 1.0, 2.0, 0.0, 2.0, 1.0, 3.0, 0.0, 3.0, 1.0, 4.0, 0.0, 4.0, 1.0]
        var y: List[Float32] = [0.0, 4.0, 0.0, 6.0, 0.0, 4.0, 0.0, 6.0]
        var given = Kw()
        given.put_numbers(String("AMT"), [100.0, 0.0, 100.0, 0.0, 100.0, 0.0, 100.0, 0.0])
        pb_fit_kw(model, x, 8, 2, y, given)
        # nine records of four subjects, out of order: subject 1 a bolus of 100, 2 one of 200, 3 an infusion of 100 over
        # one hour, 7 (not fitted) a bolus of 100
        var asked: List[Float32] = [2.0, 1.0, 3.0, 2.0, 1.0, 0.0, 2.0, 0.0, 1.0, 2.0, 3.0, 0.0, 1.0, 1.0, 7.0, 0.0,
                                    3.0, 1.0]
        var doses = Kw()
        doses.put_text(String("kind"), String("pred"))
        doses.put_numbers(String("AMT"), [0.0, 0.0, 100.0, 200.0, 0.0, 100.0, 0.0, 100.0, 0.0])
        doses.put_numbers(String("RATE"), [0.0, 0.0, 0.0, 0.0, 0.0, 100.0, 0.0, 0.0, 0.0])
        var want: List[Float64] = [10.0, 3.6067376, 10.0, 20.0, 2.5, 0.0, 5.0, 10.0, 7.2134752]
        _both(model, String("predict"), MEMBER_OP_PREDICT, asked, 2, doses, want, 1e-4)
        # at each subject's own etas: the same bits from a slot, and the subject the fit did not see at eta 0
        var own = Kw()
        own.put_numbers(String("AMT"), [0.0, 0.0, 100.0, 200.0, 0.0, 100.0, 0.0, 100.0, 0.0])
        var host = f64s(pb_call_kw(model, String("predict"), asked, 9, 2, own)[0])
        require(host[6] < 4.999, "subject 1's own prediction at 1 h is its population's: " + String(host[6]))
        require(abs(host[7] - 10.0) <= 1e-4,"subject 7: " + String(host[7]))
        if _on_gpu(model):
            var handed = _handed(model, String("predict"), MEMBER_OP_PREDICT, asked, 2, own)
            require(len(handed) == len(host), "a slot's own predictions: " + String(len(handed)))
            for i in range(len(host)):  # small-loop(the nine records)
                require(handed[i] == host[i], "a slot's own prediction differs from host rows at " + String(i))
        # the refusals, in one text: a TIME that is not finite, and the 33rd infusion running at once (100 at 1 an hour,
        # one an hour, given last first: the 33rd is the first record)
        var untimed: List[Float32] = [1.0, 0.0, 1.0, nan_f32()]
        _refused(model, untimed, 2, Kw(), String("TIME must be finite (record 1)"))
        var crowd = List[Float32](capacity=66)
        var amounts = List[Float64](capacity=33)
        var rates = List[Float64](capacity=33)
        for i in range(33):  # small-loop(the doses)
            crowd.append(Float32(1.0))
            crowd.append(Float32(32 - i))
            amounts.append(100.0)
            rates.append(1.0)
        var infusions = Kw()
        infusions.put_numbers(String("AMT"), amounts^)
        infusions.put_numbers(String("RATE"), rates^)
        _refused(model, crowd, 2, infusions, String("infusions running"))
        _refused(model, crowd, 2, infusions, String("(record 0)"))
    finally:
        pb_free(model)


def handed_case(which: Int) raises:
    if which == 0:
        _mlp()
    elif which == 1:
        _cnn()
    else:
        _nlme()


def test_models_read_a_slot() raises:
    check_cases_serial("a prediction of a slot", 3, handed_case)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
