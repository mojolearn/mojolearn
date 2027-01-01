# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Parity of the old Python Session optimizer test (audit parity-tests E, chunk 5, 2026-12-09), host column: what
bindings/mojolearn/tests/test_ops_optimizer.py::test_step_refusals (last at e8b04101e1^) checked of the core and no
current native check did. The other refusals of that test (a step before backward, a parameter that is not
trainable or is listed twice, another optimizer's id, zero_grad outside a recording session) are
checks/native_tests/ops_optimizer.mojo `_refusals`; Lion, Adamax and NAdam being accepted is
checks/native_tests/core_ops_session_blocks.mojo; an unknown kind is ops_optimizer_requests.mojo
`run_request_metadata`. The Python exception classes are the Python adapter's (not carried: no new Python tests).

Cases (each independent, its own OpsSession on its own HostExec, so they run across the host cores):
  0  s.optimizer("sgd", nesterov=True) (momentum 0) is refused: Nesterov needs SGD with momentum > 0;
  1  s.optimizer("adam", lr=-0.5) is refused: the learning rate must be 0 or more (lane w719: 0 itself is served, as
     torch.optim serves it);
  2  the defaults the old test then stepped with (adam, lr 0.01) are accepted (the refusals are not blanket).

Entry called (exists today): autograd/ops_api.mojo `OpsSession.optimizer(ints, fs)` (ints = [kind, nesterov,
schedule, step size], fs = [lr, momentum, beta1, beta2, eps, weight_decay, gamma]), as ops_optimizer.mojo calls it.
"""
from std.testing import TestSuite
from sequence.exec import HostExec
from sequence.ops import OPT_SGD, OPT_ADAM
from autograd.epoch_schedule import SCHED_CONSTANT
from autograd.ops_api import OpsSession
from checks.native_tests.testsuite_cases import check_cases, require

comptime OPTIMIZER_CASES = 3


def _case(which: Int) raises:
    var s = OpsSession[HostExec](HostExec(), True)
    var ints: List[Int] = [OPT_ADAM, 0, SCHED_CONSTANT, 1]
    var fs: List[Float32] = [0.01, 0.0, 0.9, 0.999, 1e-8, 0.0, 1.0]
    var want = String("")
    if which == 0:
        ints[0] = OPT_SGD
        ints[1] = 1
        want = String("Nesterov momentum needs sgd with momentum > 0")
    elif which == 1:
        fs[0] = -0.5
        want = String("the learning rate must be 0 or more")
    var said = String("")
    var opt = 0
    try:
        opt = s.optimizer(ints, fs)
    except error:
        said = String(error)
    s.close()
    if which == 2:
        require(said.byte_length() == 0 and opt >= 1, "adam with lr 0.01 was refused: '" + said + "'")
    else:
        require(said.byte_length() > 0, "an optimizer the old Session refused was accepted ('" + want + "')")
        require(want in said, "refused as '" + said + "', expected the words '" + want + "'")


def test_optimizer_settings_refused() raises:
    check_cases("optimizer settings", OPTIMIZER_CASES, _case)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
