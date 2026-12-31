# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A Sequential's group of elementwise layers as one launch, COUNTED (lane w1218; autograd/model.mojo THE SEQUENTIAL'S
CHAIN; an experiment, default off: -D MOJOLEARN_MODEL_CHAIN_FUSION=1 with -D MOJOLEARN_GRAPH_CHAIN_FUSION=1).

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
"""
from std.testing import TestSuite
from sequence.exec_trait import Exec
from sequence.exec import HostExec
from sequence.exec_device import DeviceExec
from autograd.tape import Tape
from autograd.model import MODEL_CHAIN, OUT_RAW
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


# One case: the host column on a host executor; the device column on the one device context.
def test_sequential_chain_group() raises:
    comptime if CPU_COLUMN_BUILD:
        def host_case(which: Int) raises:
            var host = HostExec()
            run_chain_group(host)
        check_cases("sequential_chain_group", 1, host_case)
    else:
        def device_case(which: Int) raises:
            var dev = DeviceExec()
            run_chain_group(dev)
        check_cases_serial("sequential_chain_group", 1, device_case)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
