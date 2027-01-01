# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A Sequential's group of elementwise layers as one launch, COUNTED (lane w1218; autograd/model.mojo THE SEQUENTIAL'S
CHAIN; the default where the build holds the chain's kernels since audit w1251a, -D MOJOLEARN_MODEL_CHAIN_FUSION_OFF=1
ends it; "the two defines" in the words below reads "the chain's kernels").

A verify lane cannot ask for a build define, so the counts are checked here, in a program built with or without the
two defines; the check holds in both and says which build it is.

The model, on a (2, 3) batch: Linear(3 -> 3) with W the identity and a zero bias, Dropout (the identity in a predict,
and no activation, so the Linear takes no layer into its launch), Tanh, ReLU, Sigmoid.
  x = (0, -1, 2 | 0.5, -3, 0). The Linear answers x (a product with the identity and +0.0, exact).
  BY HAND, the entries where it is exact: x = 0: tanh 0, relu 0, sigmoid 1/2; x = -1 and x = -3: tanh < 0, relu 0,
  sigmoid 1/2. So entries 0, 1, 4 and 5 are 0.5.
  EVERY entry: the words of the tape's own tanh, relu and sigmoid launched one after another on x (the unfused
  operations), bit for bit.
The launches of the predict:
  with both defines     ONE OP_IMP_CHAIN_FWD (the group Tanh, ReLU, Sigmoid) and no OP_AG_UNARY_FWD
  without them          no OP_IMP_CHAIN_FWD and THREE OP_AG_UNARY_FWD (one a layer)

The fault arm: autograd/sabotage/w1218_group_drops_its_last_layer.patch (the group's step count one short: the answer
is relu(tanh(x)), 0 where 0.5 is expected).

CASE 1 (lane w1223), THE GROUP IN TRAINING: a version-2 model on a (2, 2) batch: Linear(2 -> 2), ReLU (it rides in the
Linear's launch), ReLU, ReLU: the last two are a group behind a trained layer, so a gradient flows through it. Two
epochs of SGD (rate 1/4) on x = (1, -2 | 3, 0.5) against y = 0, one batch an epoch: two steps.
  THE REFERENCE, BY ARGUMENT, IN EVERY BUILD: the twin model Linear(2 -> 2), ReLU, fitted with the same seed. relu of a
  relu's answer is that answer, word for word (z if z > 0 else +0.0, on a word that is already one of the two), and a
  relu's backward is "the upstream where the RESULT is positive", the same mask at each of the three, so the three
  relus' gradient is the one relu's, word for word: the two models' parameters are the same words after every step,
  whatever a build fuses. The Linear is both models' first layer, so both start from the same words.
  THE LAUNCHES OF THE FIT, counted: with the chain's backward (the model's define, the chain's and
  MOJOLEARN_GRAPH_CHAIN_BACKWARD) each step records the group as ONE node: OP_CHN_VJP runs once a step, 2 in all, and
  the forward's OP_IMP_CHAIN_FWD at least once a step; without the chain's backward the group stays its two layers on
  a gradient's way: no OP_IMP_CHAIN_FWD and no OP_CHN_VJP in the fit.
  The fault arm: autograd/sabotage/w1223_group_recorded_without_its_operand.patch (the recorded group says no operand
  wants a gradient: nothing flows back through it, the Linear is not trained, and the parameters differ from the twin's).

CASE 2 (lane w1233's audit), THE SAME STEP BY HAND: case 1 holds the group to a twin, whose words no hand worked. Here
the model of case 1 (and its twin) takes ONE step from weights written by hand. One fitted epoch makes the model's
state; then EVERY parameter is set to 1/2 (the two rows of W and the bias alike, so the answer does not depend on where
the description lays W and b) and one more epoch is run with resume: one step of SGD at the rate 1/4 on the same batch.
  BY HAND, exact in float32: row (1, -2): z = 1/2 - 1 + 1/2 = 0 at both units, every relu answers 0 and passes nothing
  back. Row (3, 1/2): z = 3/2 + 1/4 + 1/2 = 9/4 at both units, and the three relus leave it. The loss is the mean of the
  four squares: its gradient in the row's two answers is 2 (9/4) / 4 = 9/8, which the relus pass (9/4 is positive).
  dW = x^T delta: 3 (9/8) = 27/8 in the row of the first input, (1/2)(9/8) = 9/16 in the row of the second; db = 9/8.
  After the step: 1/2 - 27/32 = -11/32 = -0.34375 (twice), 1/2 - 9/64 = 23/64 = 0.359375 (twice) and
  1/2 - 9/32 = 7/32 = 0.21875 (twice): the six parameters hold each of the three numbers twice, in every build, for
  three relus (a group on a gradient's way) and for one. A group that passed nothing back leaves 1/2 six times.
"""
from std.testing import TestSuite
from sequence.exec_trait import Exec
from sequence.exec import HostExec
from sequence.exec_device import DeviceExec
from autograd.tape import Tape
from autograd.model import MODEL_CHAIN, MODEL_CHAIN_TRAIN  # lane w1223: the group in training
from autograd.model_description import LOSS_MSE, OUT_RAW, TARGET_DENSE
from autograd.chain_ops import OP_CHN_VJP
from autograd.ops import OP_AG_UNARY_FWD
from autograd.import_ops import OP_IMP_CHAIN_FWD
from checks.native_tests.training_sequential_common import SeqModel, L_TANH, L_RELU, L_SIGMOID, L_DROPOUT
from checks.native_tests.ops_higher_common import same_words
from checks.native_tests.testsuite_cases import check_cases, check_cases_serial, CPU_COLUMN_BUILD, require


def run_chain_group[E: Exec](mut ex: E) raises:
    var m = SeqModel()
    m.linear(3)
    m.layer(L_DROPOUT, f=0.5)
    m.act(L_TANH)
    m.act(L_RELU)
    m.act(L_SIGMOID)
    # W (3, 3) the identity, then the bias (3 zeros)
    var params: List[Float32] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
    m.params = params^
    var xs: List[Float32] = [0.0, -1.0, 2.0, 0.5, -3.0, 0.0]
    # the unfused operations, on a tape of the check's own
    var tape = Tape()
    var want = List[Float32]()
    try:
        var t = tape.tensor(ex, xs, 2, 3, False)
        var r = tape.sigmoid(ex, tape.relu(ex, tape.tanh(ex, t)))
        want = tape.values(ex, r)
    except error:
        tape.release(ex)
        raise error
    tape.release(ex)
    ex.execution_profile_begin()
    var got = m.predict(ex, xs, 2, 3, OUT_RAW)
    var counted = ex.execution_profile_end()
    var chains = 0
    var maps = 0
    for k in range(len(counted.ops)):  # small-loop(the profile's operation codes)
        if counted.ops[k] == OP_IMP_CHAIN_FWD:
            chains = counted.calls[k]
        if counted.ops[k] == OP_AG_UNARY_FWD:
            maps = counted.calls[k]
    var built = " (built with the two defines)" if MODEL_CHAIN else " (built without the two defines)"
    var want_chains = 1 if MODEL_CHAIN else 0
    var want_maps = 0 if MODEL_CHAIN else 3
    require(chains == want_chains, "sequential chain group: " + String(chains) + " chain launches, expected "
            + String(want_chains) + built)
    require(maps == want_maps, "sequential chain group: " + String(maps) + " elementwise launches, expected "
            + String(want_maps) + built)
    same_words(got, want, "sequential chain group: the predict against the unfused operations")
    var half = Float32(0.5)
    require(got[0] == half and got[1] == half and got[4] == half and got[5] == half,
            "sequential chain group: the entries worked by hand are 0.5")
    _ = len(xs)


def _fit_relus[E: Exec](mut ex: E, relus: Int, count: Bool, mut chains: Int, mut backs: Int) raises -> List[Float32]:
    """The parameters after two steps of the module note's fit of Linear(2 -> 2) and `relus` ReLU layers (a version-2
    description: its backward is handed ModelRules); with `count`, the fit's chain launches."""
    var m = SeqModel()
    m.sample.append(2)
    m.linear(2)
    for k in range(relus):
        m.act(L_RELU)
    m.compile(LOSS_MSE, "sgd", 0.25)
    var xs: List[Float32] = [1.0, -2.0, 3.0, 0.5]
    var ys: List[Float32] = [0.0, 0.0, 0.0, 0.0]
    if count:
        ex.execution_profile_begin()
    _ = m.fit(ex, xs, 2, 2, ys, 2, TARGET_DENSE, 2, 2, 0, 7)
    if count:
        var counted = ex.execution_profile_end()
        for k in range(len(counted.ops)):  # small-loop(the profile's operation codes)
            if counted.ops[k] == OP_IMP_CHAIN_FWD:
                chains = counted.calls[k]
            if counted.ops[k] == OP_CHN_VJP:
                backs = counted.calls[k]
    _ = len(xs)
    _ = len(ys)
    return m.params.copy()


def run_chain_group_training[E: Exec](mut ex: E) raises:
    """Case 1 of the module note: the group in training against its twin, and the fit's launches."""
    var chains = 0
    var backs = 0
    var none_forward = 0
    var none_backward = 0
    var got = _fit_relus(ex, 3, True, chains, backs)
    var want = _fit_relus(ex, 1, False, none_forward, none_backward)
    same_words(got, want, "sequential chain group, training: the parameters against the twin with one ReLU")
    var built = " (built with the chain's backward)" if MODEL_CHAIN_TRAIN else " (built without the chain's backward)"
    var want_backs = 2 if MODEL_CHAIN_TRAIN else 0
    require(backs == want_backs, "sequential chain group, training: " + String(backs) + " chain backward launches, "
            + "expected " + String(want_backs) + built)
    if MODEL_CHAIN_TRAIN:
        require(chains >= 2, "sequential chain group, training: " + String(chains)
                + " chain launches in two steps, expected one a step at least" + built)
    else:
        require(chains == 0, "sequential chain group, training: " + String(chains)
                + " chain launches on a gradient's way, expected none" + built)


def _step_by_hand[E: Exec](mut ex: E, relus: Int, label: String) raises:
    """Case 2 of the module note for Linear(2 -> 2) and `relus` ReLU layers: one step from parameters that are all 1/2."""
    var m = SeqModel()
    m.sample.append(2)
    m.linear(2)
    for k in range(relus):
        m.act(L_RELU)
    m.compile(LOSS_MSE, "sgd", 0.25)
    var xs: List[Float32] = [1.0, -2.0, 3.0, 0.5]
    var ys: List[Float32] = [0.0, 0.0, 0.0, 0.0]
    _ = m.fit(ex, xs, 2, 2, ys, 2, TARGET_DENSE, 1, 2, 0, 7)
    require(len(m.params) == 6, label + ": the model holds " + String(len(m.params)) + " parameters, expected 6")
    for i in range(len(m.params)):  # small-loop(six parameters)
        m.params[i] = Float32(0.5)
    _ = m.fit(ex, xs, 2, 2, ys, 2, TARGET_DENSE, 1, 2, 0, 7, True)
    var want: List[Float32] = [-0.34375, 0.359375, 0.21875]
    for v in range(3):  # small-loop(the three numbers of the note)
        var count = 0
        for i in range(len(m.params)):  # small-loop(six parameters)
            if m.params[i] == want[v]:
                count += 1
        require(count == 2, label + ": after the step by hand " + String(count) + " parameters hold the note's number "
                + String(v) + " (-11/32, 23/64, 7/32 in turn), expected 2 each")
    _ = len(xs)
    _ = len(ys)


def run_chain_group_by_hand[E: Exec](mut ex: E) raises:
    """Case 2 of the module note: the group in training, and its twin, each against the numbers worked by hand."""
    _step_by_hand(ex, 3, "sequential chain group, by hand, three relus")
    _step_by_hand(ex, 1, "sequential chain group, by hand, one relu")


# Three cases: the host column on a host executor each; the device column on the one device context, one after another.
def test_sequential_chain_group() raises:
    comptime if CPU_COLUMN_BUILD:
        def host_case(which: Int) raises:
            var host = HostExec()
            if which == 0:
                run_chain_group(host)
            elif which == 1:
                run_chain_group_training(host)
            else:
                run_chain_group_by_hand(host)
        check_cases("sequential_chain_group", 3, host_case)
    else:
        def device_case(which: Int) raises:
            var dev = DeviceExec()
            if which == 0:
                run_chain_group(dev)
            elif which == 1:
                run_chain_group_training(dev)
            else:
                run_chain_group_by_hand(dev)
        check_cases_serial("sequential_chain_group", 3, device_case)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
