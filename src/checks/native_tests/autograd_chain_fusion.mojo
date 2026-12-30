# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A chain of elementwise steps as one launch, COUNTED (lane w1176; ~/mojolearn-evidence/w1176/fusion.md).

The two experiments this file is the check of are build defines, default off (AGENTS.md "Experiments"):
  -D MOJOLEARN_GRAPH_CHAIN_FUSION=1    the graph passes make a run of elementwise operations one node (`chain`)
  -D MOJOLEARN_GRAPH_DEFAULT_PASSES=1  a program's default run and a fit's step read the graph passes' description
A verify lane cannot ask for a build define, so the COUNTS are checked here, in a program compiled with or without them:
`tools/ops/native_testsuite.sh one <column> -D MOJOLEARN_GRAPH_CHAIN_FUSION=1 -D MOJOLEARN_GRAPH_DEFAULT_PASSES=1
autograd_chain_fusion`. The check holds in BOTH builds and says which it is:

  every case, either build   the program's default run answers the eager session's words, word for word (the eager
                             session never fuses: it is the unfused reference), twice
  without the defines        the passes remove no operation of these programs and a run makes one launch an operation
  with both defines          the passes leave the stated number of nodes and the second run makes the stated launches

The cases (values by hand in src/core/schema/verify_lanes.d/optimizer_w1176.json, the same programs):
  0  a = 2 x, b = a + w (w a row), c = relu(b), d = c c, y = d - x on (2, 2): five steps, one chain, ONE launch
  1  a = c - x (c one number, x a row of three), b = relu(a): the chain is led by its other operand, ONE launch
  2  a = relu(x) (a row), b = a + m (m of two rows), c = 2 b: one chain whose one launch does not serve the shapes: its
     three steps run one by one, THREE launches
  3  e = x expanded to 87 rows of six, b = e + e, c = relu(b), d = c / 2: 522 words (a device's four-element form, the
     last two words on the scalar body); the launches are not counted (the expansion's are its own)
"""
from std.sys.compile import is_defined
from autograd.ops_api import OpsSession
from autograd.program_kept import program_place_fixed
from autograd.program_optimize import program_optimize
from core.cast_in import CastIn
from sequence.exec_trait import Exec
from sequence.ops import FP
from checks.native_tests.ops_higher_common import tensor, op1, op2, scale, values, same_words
from checks.native_tests.core_ops_common import dims2, opi
from sequence.exec import HostExec
from sequence.exec_device import DeviceExec
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, CPU_COLUMN_BUILD, check_cases_serial, require


comptime CHAIN_FUSION_CASES = 4
#: the passes form chains (what `optimize=True` reports); and the default run reads them (what its launches show)
comptime _CHAINS = is_defined["MOJOLEARN_GRAPH_CHAIN_FUSION"]()
comptime _FUSED = _CHAINS and is_defined["MOJOLEARN_GRAPH_DEFAULT_PASSES"]()

comptime _ADD = 2
comptime _SUB = 3
comptime _MUL = 4
comptime _RELU = 6
comptime _EXPAND = 71


@fieldwise_init
struct ChainCase(Movable):
    var x: Int
    var y: Int
    var x_dims: List[Int]
    var y_dims: List[Int]
    #: the operations as captured; the nodes the passes leave with both defines; the second run's launches with both
    #: defines (-1: not counted)
    var captured: Int
    var left: Int
    var launches: Int


def _input(which: Int) -> List[Float32]:
    """The run's input of case `which` (the capture's too, so the eager session's answer is the reference)."""
    if which == 0:
        var a: List[Float32] = [1.0, -2.0, 3.0, 0.25]
        return a^
    if which == 1:
        var b: List[Float32] = [4.0, 12.0, 10.0]
        return b^
    if which == 2:
        var c: List[Float32] = [1.0, -3.0]
        return c^
    var d: List[Float32] = [1.0, -2.0, 3.0, -4.0, 5.0, -6.0]
    return d^


def _build[E: Exec & Movable & Deinitable](mut s: OpsSession[E], which: Int, data: List[Float32]) raises -> ChainCase:
    if which == 0:
        var x = tensor(s, data, dims2(2, 2))
        var row: List[Float32] = [0.5, -0.5]
        var w = tensor(s, row, dims2(1, 2))
        var c = op1(s, _RELU, op2(s, _ADD, scale(s, x, 2.0), w))
        var y = op2(s, _SUB, op2(s, _MUL, c, c), x)
        return ChainCase(x, y, dims2(2, 2), dims2(2, 2), 5, 1, 1)
    if which == 1:
        var x = tensor(s, data, dims2(1, 3))
        var ten: List[Float32] = [10.0]
        var c = tensor(s, ten, dims2(1, 1))
        var y = op1(s, _RELU, op2(s, _SUB, c, x))
        return ChainCase(x, y, dims2(1, 3), dims2(1, 3), 2, 1, 1)
    if which == 2:
        var x = tensor(s, data, dims2(1, 2))
        var rows: List[Float32] = [10.0, 20.0, 30.0, 40.0]
        var m = tensor(s, rows, dims2(2, 2))
        var y = scale(s, op2(s, _ADD, op1(s, _RELU, x), m), 2.0)
        return ChainCase(x, y, dims2(1, 2), dims2(2, 2), 3, 1, 3)
    var x = tensor(s, data, dims2(1, 6))
    var one: List[Int] = [x]
    var e = opi(s, _EXPAND, one, dims2(87, 6), List[Float32]())
    var y = scale(s, op1(s, _RELU, op2(s, _ADD, e, e)), 0.5)
    return ChainCase(x, y, dims2(1, 6), dims2(87, 6), 4, 2, -1)


def _count(dims: List[Int]) -> Int:
    var n = 1
    for d in dims:
        n *= d
    return n


def _run[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], pid: Int, data: List[Float32], x_dims: List[Int], y_dims: List[Int],
) raises -> List[Float32]:
    var srcs = List[CastIn]()
    srcs.append(CastIn.f32_c(Int(data.unsafe_ptr()), x_dims[0], x_dims[1]))
    var answer = List[Float32](length=_count(y_dims), fill=Float32(-7.5))
    var dsts = List[FP]()
    dsts.append(FP(unsafe_from_address=Int(answer.unsafe_ptr())))
    s.run_program(pid, srcs, dsts)
    _ = len(data)
    return answer^


def run_chain_fusion_case[E: Exec & Movable & Deinitable](mut s: OpsSession[E], which: Int) raises:
    require(which >= 0 and which < CHAIN_FUSION_CASES, "unknown chain case")
    var label = "chain case " + String(which)
    var data = _input(which)
    var built = _build(s, which, data)
    var eager = values(s, built.y, built.y_dims)
    var ins: List[Int] = [built.x]
    var outs: List[Int] = [built.y]
    var pid = s.capture(ins, outs)
    var p = s.program(pid)
    require(p.n_nodes() == built.captured, label + ": the captured program holds " + String(p.n_nodes())
            + " operations, expected " + String(built.captured))
    # what the graph passes leave (Program.inspect(optimize=True)'s count)
    var left = program_optimize(p, True).program.n_nodes()
    var want_left = built.left if _CHAINS else built.captured
    require(left == want_left, label + ": the passes leave " + String(left) + " nodes, expected " + String(want_left)
            + (" (built with the chain's define)" if _CHAINS else " (built without the chain's define)"))
    s.reset()
    # the default run, as a Program's `run` makes it: the placement (and, with the define, the passes' description) is
    # made at the first run
    program_place_fixed(s, s._program_index(pid))
    var first = _run(s, pid, data, built.x_dims, built.y_dims)
    s.ex.execution_profile_begin()
    var second = _run(s, pid, data, built.x_dims, built.y_dims)
    var counted = s.ex.execution_profile_end()
    same_words(first, eager, label + ": the program's run differs from the eager session")
    same_words(second, first, label + ": a second run differs")
    if built.launches >= 0:
        var launches = 0
        for k in range(len(counted.calls)):
            launches += counted.calls[k]
        # without the defines: one launch an operation (each of these operations is one launch; none allocates at a
        # second run)
        var want = built.launches if _FUSED else built.captured
        require(launches == want, label + ": the second run made " + String(launches) + " launches, expected "
                + String(want))


# The host column: each case on its own host session, the cases across host cores. The device column: DeviceExec
# shares sequence_ctx() and its pool, so the cases run one after another (as core_ops_program's).
def test_chain_fusion() raises:
    comptime if CPU_COLUMN_BUILD:
        def host_case(which: Int) raises:
            var s = OpsSession[HostExec](HostExec(), False)
            try:
                run_chain_fusion_case(s, which)
            except error:
                s.close()
                raise error
            s.close()
        check_cases("chain_fusion", CHAIN_FUSION_CASES, host_case)
    else:
        def device_case(which: Int) raises:
            var s = OpsSession[DeviceExec](DeviceExec(), False)
            try:
                run_chain_fusion_case(s, which)
            except error:
                s.close()
                raise error
            s.close()
        check_cases_serial("chain_fusion", CHAIN_FUSION_CASES, device_case)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
