# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A MODEL'S PREDICTION LEFT IN A SLOT OF THE DEVICE (lane w1041; core/member_handed_dst.mojo, core/member_abi.mojo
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
          with probability 1 within 1e-6, not the same one. BayesianGaussianMixture on the same rows: each row adds up to 1.
  case 7  Sequential of one linear layer whose weight 2 and bias 1 are given: 1, 7 at 0, 3 (audit w1041a, as the rest).
  case 8  LocalOutlierFactor(n_neighbors=2, novelty=True) on 0, 1, 2, 3: 1.5 is inside, 100 outside.
  case 9  SVGP on 0, 100 with y = 4, 0 (every variance 1): 4 / 2 = 2 and 0; LabelPropagation on 0, 100: (1, 0), (0, 1).
  case 10 the answers that need no kernel matrix: a GaussianProcessRegressor nothing fitted answers its prior's mean, 0; an
          SVR whose tube (epsilon = 10) holds both rows has no support row and answers one number everywhere.
  case 11 IsotonicRegression(out_of_bounds='raise') through (0, 1), (1, 2), (2, 3): 1.5 at 0.5.
  case 12 EllipticEnvelope on eight points around the origin: the origin is inside, (50, 50) outside.
  case 13 CategoricalHMM: a row's probabilities of its two states add up to 1.
  case 14 NonlinearMixedEffects with every parameter given: records without a dose answer 0.

Each case asks the host words on every column and, on a GPU column, the same rows from a slot into another: the same
values, a float64 answer rounded once to float32 (the forest's within 1e-6), and the steps of the call that came to host
memory, counted by the call itself (core/member_abi.mojo `MemberCall.crossed`, which no other thread moves): 0, but 1 for
OneClassSVM's and LocalOutlierFactor's scores before the offset and for the pairs' decisions of a three-class SVC.

Fail-proof: the arms w1041-neural-outputs-home (cases 0 and 1) and w1041-svm-outputs-home (case 4) take the capability
bit away: "leaves no answer in a slot" on a GPU column.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases_serial, require
from checks.native_tests.parity_b_common import (
    Kw, f64s, pb_call_kw, pb_fit, pb_fit_codes, pb_fit_kw, pb_free, pb_new,
)
from core.abi.abi_core import (
    MemberCall, MemberMatrix, member_call, MEMBER_BLOCK_FAMILY, MEMBER_IMPORT_DONE, MEMBER_OP_CAPABILITIES,
    MEMBER_OP_DECISION, MEMBER_OP_IMPORT, MEMBER_OP_PREDICT, MEMBER_OP_PREDICT_PROBA,
)
from core.abi.abi_nested import member_call_staged
from core.io.io_core import (
    member_device_dst, member_handoff_free, member_handoff_input, member_handoff_new, member_handoff_read,
    member_handoff_route,
)
from checks.native_tests.parity_c_common import (
    Block, add_ok, call0_refusal, fit_y, ints1, kw_float, kw_int, pc_call_refusal, predict, put_handle, seq_new, state_names,
)
from core.member_state_table import member_state_find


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


def _left(handle: Int, operation: Int, x: List[Float32], cols: Int, outs: Int, what: String,
          steps: Int = 0) raises -> List[Float32]:
    """`operation` over the rows `x` in a slot, its rows x outs answer left in another (GPU columns only), `steps` of it
    through host memory."""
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
            _ = member_call(entry[].plan.member, operation, call)
            require(call.crossed == steps, what + ": " + String(call.crossed) + " steps crossed the host, not "
                    + String(steps))
            member_handoff_read(into, Int(got.unsafe_ptr()))
        finally:
            member_handoff_free(into)
    finally:
        member_handoff_free(given)
    _ = len(x)  # read by the upload above
    return got^


def _both(handle: Int, method: String, operation: Int, x: List[Float32], cols: Int, outs: Int, want: List[Float64],
          slack: Float64, apart: Float64 = 0.0, steps: Int = 0) raises:
    """`method` over the rows `x` in host words and, on a GPU column, from a slot into a slot: `want` (none: the two alone
    are compared), the same float32 values (`apart`: a member that computes its float64 answer in float64 and its float32
    one in float32, IsolationForest)."""
    var host = f64s(pb_call_kw(handle, method, x, len(x) // cols, cols, Kw())[0])
    _agree(handle, method, operation, x, cols, outs, host, want, slack, apart, steps)


def _agree(handle: Int, method: String, operation: Int, x: List[Float32], cols: Int, outs: Int, host: List[Float64],
           want: List[Float64], slack: Float64, apart: Float64, steps: Int) raises:
    """`_both` of the host words `host`."""
    require(len(host) == len(x) // cols * outs, method + ": " + String(len(host)) + " values")
    for i in range(len(want)):  # small-loop(a case's values)
        require(abs(host[i] - want[i]) <= slack, method + " [" + String(i) + "]: " + String(host[i]) + " for "
                + String(want[i]))
    if not _on_gpu(handle):
        return
    var slot = _left(handle, operation, x, cols, outs, method, steps)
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
        _both(model, String("decision_function"), MEMBER_OP_DECISION, asked, 1, 1, want, 1e-3, 0.0, 1)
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
        _both(model, String("decision_function"), MEMBER_OP_DECISION, x, 1, 3, List[Float64](), 0.0, 0.0, 1)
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


def _mixture(name: String) raises:
    var kw = Kw()
    kw.put_int(String("n_components"), 2)
    kw.put_int(String("random_state"), 0)
    var model = pb_new(name, kw)
    try:
        var x: List[Float32] = [0.0, 0.1, 100.0, 100.1]
        var none = List[Float32]()
        pb_fit(model, x, 4, 1, none)
        var asked: List[Float32] = [0.0, 100.0]
        var got = f64s(pb_call_kw(model, String("predict_proba"), asked, 2, 1, Kw())[0])
        require(len(got) == 4, "predict_proba of two components: " + String(len(got)) + " values")
        require(abs(got[0] + got[1] - 1.0) <= 1e-6 and abs(got[2] + got[3] - 1.0) <= 1e-6, "a row's probabilities")
        if name == "GaussianMixture":  # (the Bayesian one's prior covariance is the data's, wide)
            require(max(got[0], got[1]) >= 1.0 - 1e-6 and max(got[2], got[3]) >= 1.0 - 1e-6, "a row of no component")
            require((got[0] > got[1]) != (got[2] > got[3]), "0 and 100 are of one component")
        _both(model, String("predict_proba"), MEMBER_OP_PREDICT_PROBA, asked, 1, 2, List[Float64](), 0.0)
        _codes_refused(model, asked, 1)
    finally:
        pb_free(model)


def _sequential() raises:
    var net = seq_new(ints1(1))
    try:
        add_ok(net, String("linear"), kw_int("out_features", 1))
        # configure reads the two objects' settings once, at the call: they are freed after it (a fit needs it first)
        var loss = pb_new(String("MSELoss"), Kw())
        var optimizer = 0
        var told = String("")
        try:
            optimizer = pb_new(String("SGD"), kw_float("lr", 0.01))
            var settings = Kw()
            put_handle(settings, "loss", loss)
            put_handle(settings, "optimizer", optimizer)
            told = call0_refusal(net, String("configure"), settings)
        finally:
            if optimizer != 0:
                pb_free(optimizer)
            pb_free(loss)
        require(told.byte_length() == 0, "configure refused: " + told)
        var x: List[Float32] = [0.0, 1.0]
        var y: List[Float32] = [0.0, 1.0]
        fit_y(net, x, 2, 1, 0, y, 1, 1, 0, 0)
        # the weight 2 and the bias 1
        var names = state_names(net)
        require(len(names) == 2, "a linear layer of " + String(len(names)) + " arrays")
        var weight: List[Float32] = [2.0]
        var bias: List[Float32] = [1.0]
        var square: List[Int] = [1, 1]
        var given = Block()
        given.f32(weight, square)
        given.name_last(names[0])
        given.f32(bias, ints1(1))
        given.name_last(names[1])
        var said = pc_call_refusal(net, String("load_state_dict"), List[Float32](), 0, 0, 0, Kw(), given)
        require(said.byte_length() == 0, "load_state_dict refused: " + said)
        var asked: List[Float32] = [0.0, 3.0]
        var want: List[Float64] = [1.0, 7.0]
        _agree(net, String("predict"), MEMBER_OP_PREDICT, asked, 1, 1, predict(net, asked, 2, 1, 0), want, 0.0, 0.0, 0)
    finally:
        pb_free(net)


def _inside_and_outside(model: Int, asked: List[Float32], cols: Int, steps: Int) raises:
    """decision_function of a row inside and one outside: the signs, and the slot's words."""
    var got = f64s(pb_call_kw(model, String("decision_function"), asked, 2, cols, Kw())[0])
    require(len(got) == 2 and got[0] > 0.0 and got[1] < 0.0, "the decisions have not the signs of inside and outside")
    _both(model, String("decision_function"), MEMBER_OP_DECISION, asked, cols, 1, List[Float64](), 0.0, 0.0, steps)
    _codes_refused(model, asked, cols)


def _outlier_factor() raises:
    var kw = Kw()
    kw.put_int(String("n_neighbors"), 2)
    kw.put_bool(String("novelty"), True)
    var model = pb_new(String("LocalOutlierFactor"), kw)
    try:
        var x: List[Float32] = [0.0, 1.0, 2.0, 3.0]
        var none = List[Float32]()
        pb_fit(model, x, 4, 1, none)
        var asked: List[Float32] = [1.5, 100.0]
        _inside_and_outside(model, asked, 1, 1)
    finally:
        pb_free(model)


def _far_rows() raises:
    var x: List[Float32] = [0.0, 100.0]
    var kw = Kw()
    kw.put_int(String("n_inducing"), 2)
    var process = pb_new(String("SVGP"), kw)
    try:
        var y: List[Float32] = [4.0, 0.0]
        pb_fit(process, x, 2, 1, y)
        var want: List[Float64] = [2.0, 0.0]
        _both(process, String("predict"), MEMBER_OP_PREDICT, x, 1, 1, want, 1e-4)
    finally:
        pb_free(process)
    var labels = pb_new(String("LabelPropagation"), Kw())
    try:
        var codes: List[Int32] = [0, 1]
        pb_fit_codes(labels, x, 2, 1, codes, 2)
        var want: List[Float64] = [1.0, 0.0, 0.0, 1.0]
        _both(labels, String("predict_proba"), MEMBER_OP_PREDICT_PROBA, x, 1, 2, want, 1e-6)
        _codes_refused(labels, x, 1)
    finally:
        pb_free(labels)


def _no_kernel() raises:
    var asked: List[Float32] = [0.0, 3.0]
    var prior = pb_new(String("GaussianProcessRegressor"), Kw())
    try:
        var want: List[Float64] = [0.0, 0.0]
        _both(prior, String("predict"), MEMBER_OP_PREDICT, asked, 1, 1, want, 0.0)
    finally:
        pb_free(prior)
    var kw = Kw()
    kw.put_float(String("epsilon"), 10.0)
    var tube = pb_new(String("SVR"), kw)
    try:
        var x: List[Float32] = [-1.0, 1.0]
        var y: List[Float32] = [-1.0, 1.0]
        pb_fit(tube, x, 2, 1, y)
        var got = f64s(pb_call_kw(tube, String("predict"), asked, 2, 1, Kw())[0])
        require(len(got) == 2 and got[0] == got[1], "a machine with no support row answers one number")
        _both(tube, String("predict"), MEMBER_OP_PREDICT, asked, 1, 1, List[Float64](), 0.0)
    finally:
        pb_free(tube)


def _isotonic() raises:
    var kw = Kw()
    kw.put_text(String("out_of_bounds"), String("raise"))
    var model = pb_new(String("IsotonicRegression"), kw)
    try:
        var x: List[Float32] = [0.0, 1.0, 2.0]
        var y: List[Float32] = [1.0, 2.0, 3.0]
        pb_fit(model, x, 3, 1, y)
        var asked: List[Float32] = [0.5, 2.0]
        var want: List[Float64] = [1.5, 3.0]
        _both(model, String("predict"), MEMBER_OP_PREDICT, asked, 1, 1, want, 1e-6)
    finally:
        pb_free(model)


def _envelope() raises:
    var kw = Kw()
    kw.put_float(String("support_fraction"), 1.0)
    kw.put_int(String("random_state"), 0)
    var model = pb_new(String("EllipticEnvelope"), kw)
    try:
        var x: List[Float32] = [1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0, -1.0, -1.0, 1.0]
        var none = List[Float32]()
        pb_fit(model, x, 8, 2, none)
        var asked: List[Float32] = [0.0, 0.0, 50.0, 50.0]
        _inside_and_outside(model, asked, 2, 0)
    finally:
        pb_free(model)


def _hidden_states() raises:
    var kw = Kw()
    kw.put_int(String("n_components"), 2)
    kw.put_int(String("n_iter"), 1)
    kw.put_int(String("random_state"), 0)
    var model = pb_new(String("CategoricalHMM"), kw)
    try:
        var x: List[Float32] = [0.0, 1.0, 0.0, 1.0, 1.0]
        var none = List[Float32]()
        pb_fit(model, x, 5, 1, none)
        var got = f64s(pb_call_kw(model, String("predict_proba"), x, 5, 1, Kw())[0])
        require(len(got) == 10, "predict_proba of two states: " + String(len(got)) + " values")
        for i in range(5):  # small-loop(the rows)
            require(abs(got[2 * i] + got[2 * i + 1] - 1.0) <= 1e-5, "row " + String(i) + "'s probabilities")
        _both(model, String("predict_proba"), MEMBER_OP_PREDICT_PROBA, x, 1, 2, List[Float64](), 0.0)
        _codes_refused(model, x, 1)
    finally:
        pb_free(model)


def _undosed() raises:
    # checks/native_tests/w833_handed_x.mojo's model, whose doses are judged there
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
        var x: List[Float32] = [1.0, 0.0, 1.0, 1.0, 2.0, 0.0, 2.0, 1.0, 3.0, 0.0, 3.0, 1.0, 4.0, 0.0, 4.0, 1.0]
        var y: List[Float32] = [0.0, 4.0, 0.0, 6.0, 0.0, 4.0, 0.0, 6.0]
        var given = Kw()
        given.put_numbers(String("AMT"), [100.0, 0.0, 100.0, 0.0, 100.0, 0.0, 100.0, 0.0])
        pb_fit_kw(model, x, 8, 2, y, given)
        var asked: List[Float32] = [2.0, 1.0, 1.0, 0.0, 1.0, 2.0]
        var want: List[Float64] = [0.0, 0.0, 0.0]
        _both(model, String("predict"), MEMBER_OP_PREDICT, asked, 2, 1, want, 0.0)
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
    elif which == 6:
        _mixture(String("GaussianMixture"))
        _mixture(String("BayesianGaussianMixture"))
    elif which == 7:
        _sequential()
    elif which == 8:
        _outlier_factor()
    elif which == 9:
        _far_rows()
    elif which == 10:
        _no_kernel()
    elif which == 11:
        _isotonic()
    elif which == 12:
        _envelope()
    elif which == 13:
        _hidden_states()
    else:
        _undosed()


def test_models_leave_a_slot() raises:
    check_cases_serial("a prediction left in a slot", 15, left_case)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
