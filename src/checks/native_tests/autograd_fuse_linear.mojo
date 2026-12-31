# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Matmul, a bias added and an activation as the one LINEAR node (lane w1200b; autograd/program_optimize.mojo
`_fuse_linear`; the reading that proves the words equal: ~/mojolearn-evidence/w1200/proofs.md part F).

The pass is the default since lane w1223's judgment (autograd/program_optimize.mojo GRAPH_FUSE_LINEAR); -D
MOJOLEARN_GRAPH_FUSE_LINEAR_OFF=1 ends it, and the default run reads the passes' description unless -D
MOJOLEARN_GRAPH_DEFAULT_PASSES_OFF=1 ("the defines" below read "a build with the pass"). The check holds in EVERY build:

  every build   THE ANSWER, BY HAND and against the eager session's (the three operations as the user wrote them): the
                program's run gives the same words; the count of operations the graph passes leave, by build
  the defines   with MOJOLEARN_GRAPH_FUSE_LINEAR the matched layer is one operation; with MOJOLEARN_GRAPH_DEFAULT_PASSES
                too, the program's default run goes through it (so the words compared are the fused launch's)

The cases (W = ((1, 0), (0, 1), (1, -1)), a (3, 2) parameter; b = (0.5, -10), a (1, 2) parameter):
  0  r = reshape(x, (2, 3)), m = r W, a = m + b, h = relu(a) at x = ((1, 2, 3), (4, 5, 6)).
     m = ((1 + 3, 2 - 3), (4 + 6, 5 - 6)) = ((4, -1), (10, -1)); a = ((4.5, -11), (10.5, -11)); h = ((4.5, 0), (10.5, 0)).
     MATCHED: the reshape makes x a matrix at every run. Four operations as captured; two with the pass (the reshape,
     the layer); three with the chains alone (the add and the relu are a chain).
  1  the same without the reshape: m = x W. NOT MATCHED: a program input's rank is not fixed by the description (a run
     with other shapes may hand a vector). Three operations; two with the chains (add, relu), in every build.
  2  case 0 with the bias as the add's FIRST operand: a = b + m. NOT MATCHED (the epilogue adds the bias to the product,
     in that order). Four operations; three with the chains.
  3  case 0 at x = ((-0.0, 1e-40, 3), (-4, 0, 0)): a negative zero and a subnormal among the inputs (every load flushes
     the subnormal to +0.0 and keeps the zero's sign). m = ((3, -3), (-4, 0)) with -0.0 * 1 + 0 * 0 + 3 * 1 = 3 and
     -0.0 * 0 + 0 * 1 + 3 * -1 = -3; a = ((3.5, -13), (-3.5, -10)); h = ((3.5, 0), (0, 0)). Counted as case 0.
"""
from std.sys.compile import is_defined
from autograd.ops_api import OpsSession
from autograd.program_kept import program_place_fixed
from autograd.program_optimize import program_optimize, GRAPH_CHAIN_FUSION
from core.cast_in import CastIn
from sequence.exec_trait import Exec
from sequence.ops import FP
from checks.native_tests.ops_higher_common import tensor, op1, op2, values, same_words
from checks.native_tests.core_ops_common import dims2, opi
from sequence.exec import HostExec
from sequence.exec_device import DeviceExec
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, CPU_COLUMN_BUILD, check_cases_serial, require


comptime FUSE_LINEAR_CASES = 4
comptime _LINEAR = not is_defined["MOJOLEARN_GRAPH_FUSE_LINEAR_OFF"]()  # (lane w1223: the pass is the default)
comptime _CHAINS = GRAPH_CHAIN_FUSION  # (lane w1251: the chains are the default; the pass's own switch, not a raw define)

comptime _MATMUL = 1
comptime _ADD = 2
comptime _RELU = 6
comptime _RESHAPE = 14


def run_fuse_linear_case[E: Exec & Movable & Deinitable](mut s: OpsSession[E], which: Int) raises:
    require(which >= 0 and which < FUSE_LINEAR_CASES, "unknown linear fusion case")
    var label = "linear fusion case " + String(which)
    var data: List[Float32] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    var want: List[Float32] = [4.5, 0.0, 10.5, 0.0]
    if which == 3:
        var odd: List[Float32] = [-0.0, 1e-40, 3.0, -4.0, 0.0, 0.0]
        var odd_want: List[Float32] = [3.5, 0.0, 0.0, 0.0]
        data = odd^
        want = odd_want^
    var weights: List[Float32] = [1.0, 0.0, 0.0, 1.0, 1.0, -1.0]
    var biases: List[Float32] = [0.5, -10.0]
    var x = tensor(s, data, dims2(2, 3))
    var w = tensor(s, weights, dims2(3, 2))
    var b = tensor(s, biases, dims2(1, 2))
    var into = x
    if which != 1:
        var one: List[Int] = [x]
        into = opi(s, _RESHAPE, one, dims2(2, 3), List[Float32]())
    var m = op2(s, _MATMUL, into, w)
    var a = op2(s, _ADD, b, m) if which == 2 else op2(s, _ADD, m, b)
    var h = op1(s, _RELU, a)
    var eager = values(s, h, dims2(2, 2))
    same_words(eager, want, label + ": the eager session's answer, by hand")
    var ins: List[Int] = [x]
    var outs: List[Int] = [h]
    var pid = s.capture(ins, outs)
    var p = s.program(pid)
    var captured = 3 if which == 1 else 4
    require(p.n_nodes() == captured, label + ": the captured program holds " + String(p.n_nodes())
            + " operations, expected " + String(captured))
    # what the graph passes leave: the matched layer is one operation (cases 0 and 3, with the pass's define); else the
    # add and the relu are a chain where the chains' define is on, and nothing moves without either
    var matched = _LINEAR and (which == 0 or which == 3)
    var want_left = captured
    if matched:
        want_left = 2
    elif _CHAINS:
        want_left = captured - 1
    var left = program_optimize(p, True).program.n_nodes()
    require(left == want_left, label + ": the passes leave " + String(left) + " operations, expected "
            + String(want_left))
    s.reset()
    # the default run, as a Program's `run` makes it (with MOJOLEARN_GRAPH_DEFAULT_PASSES it reads the passes' description)
    program_place_fixed(s, s._program_index(pid))
    var srcs = List[CastIn]()
    srcs.append(CastIn.f32_c(Int(data.unsafe_ptr()), 2, 3))
    var answer = List[Float32](length=4, fill=Float32(-7.5))
    var dsts = List[FP]()
    dsts.append(FP(unsafe_from_address=Int(answer.unsafe_ptr())))
    s.run_program(pid, srcs, dsts)
    _ = len(data)
    same_words(answer, want, label + ": the program's run, by hand")
    same_words(answer, eager, label + ": the program's run differs from the eager session")


# The host column: each case on its own host session, the cases across host cores. The device column: DeviceExec shares
# sequence_ctx() and its pool, so the cases run one after another (as autograd_chain_fusion's).
def test_fuse_linear() raises:
    comptime if CPU_COLUMN_BUILD:
        def host_case(which: Int) raises:
            var s = OpsSession[HostExec](HostExec(), False)
            try:
                run_fuse_linear_case(s, which)
            except error:
                s.close()
                raise error
            s.close()
        check_cases("fuse_linear", FUSE_LINEAR_CASES, host_case)
    else:
        def device_case(which: Int) raises:
            var s = OpsSession[DeviceExec](DeviceExec(), False)
            try:
                run_fuse_linear_case(s, which)
            except error:
                s.close()
                raise error
            s.close()
        check_cases_serial("fuse_linear", FUSE_LINEAR_CASES, device_case)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
