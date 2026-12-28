# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A MODEL'S PREDICTION LEFT IN A SLOT OF THE DEVICE (lane w1041; core/member_predict_dst.mojo, core/member_abi.mojo
MEMBER_DEVICE_DST_PREDICT), for the answers no explainer asks for (a decision_function) and for the networks, whose
weights are GIVEN here (the member's own IMPORT, as checks/native_tests/w833_handed_x.mojo does), so no number rests on a
training.

  case 0  MLPRegressor, two identity units: 3 x + 4; x = 2, -1, 0 answers 10, 1, 4 exactly.
  case 1  CNNClassifier of w833_handed_x: predict_proba of x = ln 3, 0 is (1/4, 3/4), (1/2, 1/2); its predict is refused.
  case 2  IsolationForest of two trees on 0, 0, 0, 1: each tree's root parts the three zeros from the one, so the row 1
          has path length 1 and the score 2^(-1 / c(4)), c(4) = 2 (ln 3 + 0.5772157) - 3/2 = 1.851656; its
          decision_function is 1/2 - 0.687747 = -0.187747. A zero's path is 1 + c(3) = 2.207392: 1/2 - 0.437667 = 0.062333.
          Its predict (1, -1: integers) is refused.
  case 3  OneClassSVM(nu=0.5, gamma=0.1) on -1, 1: the duals are 1/2 and 1/2, the offset (1 + exp(-0.4)) / 2 = 0.835160;
          decision_function at 0.5 is 0.886913 - 0.835160 = 0.051753, at 100 it is -0.835160.
  case 4  SVC(kernel='linear') of three classes on 0, 2, 4: decision_function's largest column of each training row is its
          class; its predict is refused.
  case 5  the linear families, whose explainers never call the member in `identical` (xtrees/explain_member.mojo
          `_linear_route`): LinearRegression on y = 2 x + 1 (1, 7 at 0, 3) and Lasso and OrthogonalMatchingPursuit on the
          same rows; LogisticRegression, LinearSVC and SGDClassifier on -1, 1: the decision's sign is the class's, the
          host words' values in the slot, a codes' predict refused.
  case 6  GaussianMixture of two components on 0, 0.1, 100, 100.1: predict_proba at 0 and 100 names one component each
          with probability 1 within 1e-6, not the same one.

Each case asks the host words on every column and, on a GPU column, the same rows from a slot into another: the same
values, a float64 answer rounded once to float32 (the forest's within 1e-6), and NO crossing between host and device during the call
(core/resident_upload_count.mojo RUC_HANDOFF).

Fail-proof: the arms w1041-neural-outputs-home (cases 0 and 1) and w1041-svm-outputs-home (case 4) take the capability
bit away: "leaves no answer in a slot" on a GPU column.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases_serial, require
from checks.native_tests.parity_b_common import Kw, f64s, pb_call_kw, pb_fit, pb_fit_codes, pb_free, pb_new
from core.member_abi import (
    MemberCall, MemberMatrix, member_call, member_call_staged, MEMBER_BLOCK_FAMILY, MEMBER_IMPORT_DONE,
    MEMBER_OP_CAPABILITIES, MEMBER_OP_DECISION, MEMBER_OP_IMPORT, MEMBER_OP_PREDICT, MEMBER_OP_PREDICT_PROBA,
)
from core.member_device_io import (
    member_device_dst, member_handoff_free, member_handoff_input, member_handoff_new, member_handoff_read,
    member_handoff_route,
)
from core.member_state_table import member_state_find
from core.resident_upload_count import handoff_crossings


def _give(handle: Int, block: Int, words: List[Float32], done: Bool) raises:
    """One parameter block of the fitted state `handle` replaced by `words` (the member's IMPORT)."""
    var entry = member_state_find(handle)
    var call = MemberCall(entry[].plan.route, entry[].state)
    call.block = block
    call.flags = MEMBER_IMPORT_DONE if done else 0
    call.x = MemberMatrix(Int(words.unsafe_ptr()), 1, len(words))
    _ = member_call(entry[].plan.member, MEMBER_OP_IMPORT, call)
    _ = len(words)  # copied by the import above


def _on_gpu(handle: Int) raises -> Bool:
    return member_handoff_route(member_state_find(handle)[].plan.route)


def _left(handle: Int, operation: Int, x: List[Float32], cols: Int, outs: Int, what: String) raises -> List[Float32]:
    """`operation` over the rows `x` in a slot, its rows x outs answer left in another (GPU columns only)."""
    var entry = member_state_find(handle)
    var asked = MemberCall(entry[].plan.route, entry[].state)
    var caps = member_call(entry[].plan.member, MEMBER_OP_CAPABILITIES, asked)
    require(member_device_dst(caps, operation), what + " leaves no answer in a slot on a GPU column")
    var rows = len(x) // cols
    var got = List[Float32](length=rows * outs, fill=Float32(0))
    var given = member_handoff_input(entry[].plan.route, Int(x.unsafe_ptr()), rows, cols)
    try:
        var into = member_handoff_new(entry[].plan.route, rows, outs)
        try:
            var call = member_call_staged(entry[].plan, entry[].state)
            call.x = given.view()
            call.dst = into.view()
            var before = handoff_crossings()
            _ = member_call(entry[].plan.member, operation, call)
            require(handoff_crossings() == before, what + ": the answer crossed the host")
            member_handoff_read(into, Int(got.unsafe_ptr()))
        finally:
            member_handoff_free(into)
    finally:
        member_handoff_free(given)
    _ = len(x)  # read by the upload above
    return got^


def _both(handle: Int, method: String, operation: Int, x: List[Float32], cols: Int, outs: Int, want: List[Float64],
          slack: Float64, apart: Float64 = 0.0) raises:
    """`method` over the rows `x` in host words and, on a GPU column, from a slot into a slot: `want` (none: the two alone
    are compared), the same float32 values (`apart`: a member that computes its float64 answer in float64 and its float32
    one in float32, IsolationForest)."""
    var host = f64s(pb_call_kw(handle, method, x, len(x) // cols, cols, Kw())[0])
    require(len(host) == len(x) // cols * outs, method + ": " + String(len(host)) + " values")
    for i in range(len(want)):  # small-loop(a case's values)
        require(abs(host[i] - want[i]) <= slack, method + " [" + String(i) + "]: " + String(host[i]) + " for "
                + String(want[i]))
    if not _on_gpu(handle):
        return
    var slot = _left(handle, operation, x, cols, outs, method)
    for i in range(len(host)):  # small-loop(a case's values)
        require(abs(Float64(slot[i]) - Float64(Float32(host[i]))) <= apart, method + " in a slot differs from host words at " + String(i) + ": "
                + String(slot[i]) + " for " + String(host[i]))


def _codes_refused(handle: Int, x: List[Float32], cols: Int) raises:
    """predict of classes or integers into a slot is refused in words (GPU columns only)."""
    if not _on_gpu(handle):
        return
    var said = String("")
    try:
        _ = _left(handle, MEMBER_OP_PREDICT, x, cols, 1, String("predict"))
    except error:
        said = String(error)
    require(said.find("class codes or integers") >= 0, "predict into a slot: '" + said + "'")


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
        var weights: List[Float32] = [1.0, 1.0, 0.0, 1.0, 2.0, 1.0, 3.0]
        _give(net, MEMBER_BLOCK_FAMILY, weights, True)
        var asked: List[Float32] = [2.0, -1.0, 0.0]
        var want: List[Float64] = [10.0, 1.0, 4.0]
        _both(net, String("predict"), MEMBER_OP_PREDICT, asked, 1, 1, want, 0.0)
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
        _both(net, String("predict_proba"), MEMBER_OP_PREDICT_PROBA, asked, 1, 2, want, 1e-6)
        _codes_refused(net, asked, 1)
    finally:
        pb_free(net)


def _forest() raises:
    var kw = Kw()
    kw.put_int(String("n_estimators"), 2)
    kw.put_int(String("random_state"), 0)
    var model = pb_new(String("IsolationForest"), kw)
    try:
        var x: List[Float32] = [0.0, 0.0, 0.0, 1.0]
        var none = List[Float32]()
        pb_fit(model, x, 4, 1, none)
        var asked: List[Float32] = [1.0, 0.0]
        var want: List[Float64] = [-0.187747, 0.062333]
        _both(model, String("decision_function"), MEMBER_OP_DECISION, asked, 1, 1, want, 1e-4, 1e-6)
        _codes_refused(model, asked, 1)
    finally:
        pb_free(model)


def _one_class() raises:
    var kw = Kw()
    kw.put_float(String("nu"), 0.5)
    kw.put_float(String("gamma"), 0.1)
    var model = pb_new(String("OneClassSVM"), kw)
    try:
        var x: List[Float32] = [-1.0, 1.0]
        var none = List[Float32]()
        pb_fit(model, x, 2, 1, none)
        var asked: List[Float32] = [0.5, 100.0]
        var want: List[Float64] = [0.051753, -0.835160]
        _both(model, String("decision_function"), MEMBER_OP_DECISION, asked, 1, 1, want, 1e-3)
        _codes_refused(model, asked, 1)
    finally:
        pb_free(model)


def _several() raises:
    var kw = Kw()
    kw.put_text(String("kernel"), String("linear"))
    var model = pb_new(String("SVC"), kw)
    try:
        var x: List[Float32] = [0.0, 2.0, 4.0]
        var codes: List[Int32] = [0, 1, 2]
        pb_fit_codes(model, x, 3, 1, codes, 3)
        var scores = f64s(pb_call_kw(model, String("decision_function"), x, 3, 1, Kw())[0])
        require(len(scores) == 9, "decision_function of three classes: " + String(len(scores)) + " values")
        for i in range(3):  # small-loop(the rows)
            for c in range(3):  # small-loop(the classes)
                require(c == i or scores[3 * i + c] < scores[3 * i + i], "row " + String(i) + " is not of its own class")
        _both(model, String("decision_function"), MEMBER_OP_DECISION, x, 1, 3, List[Float64](), 0.0)
        _codes_refused(model, x, 1)
    finally:
        pb_free(model)


def _line(name: String, kw: Kw, slack: Float64) raises:
    var model = pb_new(name, kw)
    try:
        var x: List[Float32] = [0.0, 1.0, 2.0, 3.0]
        var y: List[Float32] = [1.0, 3.0, 5.0, 7.0]
        pb_fit(model, x, 4, 1, y)
        var asked: List[Float32] = [0.0, 3.0]
        var want: List[Float64] = [1.0, 7.0]
        _both(model, String("predict"), MEMBER_OP_PREDICT, asked, 1, 1, want, slack)
    finally:
        pb_free(model)


def _sides(name: String, kw: Kw, proba: Bool) raises:
    var model = pb_new(name, kw)
    try:
        var x: List[Float32] = [-1.0, 1.0]
        var codes: List[Int32] = [0, 1]
        pb_fit_codes(model, x, 2, 1, codes, 2)
        var sides = f64s(pb_call_kw(model, String("decision_function"), x, 2, 1, Kw())[0])
        require(len(sides) == 2 and sides[0] < 0.0 and sides[1] > 0.0, name + "'s decision has not the classes' signs")
        _both(model, String("decision_function"), MEMBER_OP_DECISION, x, 1, 1, List[Float64](), 0.0)
        if proba:
            _both(model, String("predict_proba"), MEMBER_OP_PREDICT_PROBA, x, 1, 2, List[Float64](), 0.0)
        _codes_refused(model, x, 1)
    finally:
        pb_free(model)


def _linear() raises:
    _line(String("LinearRegression"), Kw(), 1e-4)
    var lasso = Kw()
    lasso.put_float(String("alpha"), 1e-4)
    _line(String("Lasso"), lasso, 1e-2)
    _line(String("OrthogonalMatchingPursuit"), Kw(), 1e-4)
    _sides(String("LogisticRegression"), Kw(), True)
    _sides(String("LinearSVC"), Kw(), False)
    var sgd = Kw()
    sgd.put_text(String("loss"), String("log_loss"))
    sgd.put_int(String("random_state"), 0)
    _sides(String("SGDClassifier"), sgd, True)


def _mixture() raises:
    var kw = Kw()
    kw.put_int(String("n_components"), 2)
    kw.put_int(String("random_state"), 0)
    var model = pb_new(String("GaussianMixture"), kw)
    try:
        var x: List[Float32] = [0.0, 0.1, 100.0, 100.1]
        var none = List[Float32]()
        pb_fit(model, x, 4, 1, none)
        var asked: List[Float32] = [0.0, 100.0]
        var got = f64s(pb_call_kw(model, String("predict_proba"), asked, 2, 1, Kw())[0])
        require(len(got) == 4, "predict_proba of two components: " + String(len(got)) + " values")
        require(max(got[0], got[1]) >= 1.0 - 1e-6 and max(got[2], got[3]) >= 1.0 - 1e-6, "a row of no component")
        require((got[0] > got[1]) != (got[2] > got[3]), "0 and 100 are of one component")
        _both(model, String("predict_proba"), MEMBER_OP_PREDICT_PROBA, asked, 1, 2, List[Float64](), 0.0)
        _codes_refused(model, asked, 1)
    finally:
        pb_free(model)


def left_case(which: Int) raises:
    if which == 0:
        _mlp()
    elif which == 1:
        _cnn()
    elif which == 2:
        _forest()
    elif which == 3:
        _one_class()
    elif which == 4:
        _several()
    elif which == 5:
        _linear()
    else:
        _mixture()


def test_models_leave_a_slot() raises:
    check_cases_serial("a prediction left in a slot", 7, left_case)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
