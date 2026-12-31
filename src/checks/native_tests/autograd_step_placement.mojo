# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The memory plan of a training step (lane w1200; autograd/program_step_record.mojo; the design and the proofs:
~/mojolearn-evidence/w1200/step_record.md, proofs.md).

The plan is an experiment, a build define, default off: -D MOJOLEARN_GRAPH_STEP_PLACEMENT=1. A verify lane cannot ask for
a build define, so the check is here and holds in BOTH builds:

  every build     THE PLAN, BY HAND (autograd/program_optimize.mojo `program_step_placement` is a function of the
                  description and the trained set in every build): which node's value is handed back after which node;
                  THE WEIGHTS after one step, by hand, exact in float32 (where a value lies changes no word)
  with the define a fit that carries the plan takes exactly `saved` fewer slots of the training tape than the same fit
                  with the plan taken out of the kept owner (the same build, a second session): each value handed back
                  is the next slot taken
  without it      the two fits take the same number of slots

The cases (one step of plain SGD on the program's own scalar output; one row):
  0  m1 = x w1, h1 = relu(m1), m2 = h1 w2, h2 = relu(m2), m3 = h2 w3, h3 = relu(m3), y = sum(h3)
     at x = (1, -2), w1 = (2, 3), w2 = (0.5, 1), w3 = (4, 1), rate 0.5, all three trained.
     Forward: m1 = (2, -6), h1 = (2, 0), m2 = (1, 0), h2 = (1, 0), m3 = (4, 0), h3 = (4, 0), y = 4.
     Backward: dh3 = (1, 1), dm3 = (1, 0), dw3 = h2 dm3 = (1, 0), dh2 = w3 dm3 = (4, 0), dm2 = (4, 0),
     dw2 = h1 dm2 = (8, 0), dh1 = w2 dm2 = (2, 0), dm1 = (2, 0), dw1 = x dm1 = (2, 0).
     After: w1 = (1, 3), w2 = (-3.5, 1), w3 = (3.5, 1).
     THE PLAN: a product's backward reads its operands, never the product; relu's reads its own value. So m1, m2, m3
     (nodes 0, 2, 4) are read by no backward and go after their one reader (nodes 1, 3, 5); every h is read (its own
     backward, and the next product's). Three slots saved.
  1  m = x w, h = relu(m), a = 2 h, b = a v, y = sum(b) at x = (1, 2), w = (3, 1), v = (2, 5), rate 0.25, both trained.
     Forward: m = (3, 2), h = (3, 2), a = (6, 4), b = (12, 20), y = 32.
     Backward: db = (1, 1), dv = a = (6, 4), da = v = (2, 5), dh = 2 da = (4, 10), dm = (4, 10), dw = x dm = (4, 20).
     After: w = (2, -4), v = (0.5, 4).
     THE PLAN: m (node 0) goes after relu (node 1). h stays for relu's own backward ALONE (its reader, the scale, reads
     nothing): the arm that says relu reads nothing hands it back at node 2. a stays for the product's backward ALONE:
     the arm that says a product reads nothing hands it back at node 3. One slot saved.
"""
from std.sys.compile import is_defined
from autograd.ops_api import OpsSession
from autograd.optimizer_requests import OpsOptimizerRequest
from autograd.program_kept import keep_training
from autograd.program_optimize import program_step_placement
from autograd.program_runtime import train_program_control
from autograd.rankn import ShapeN
from core.cast_in import CastIn
from sequence.exec_trait import Exec
from sequence.ops import FP
from checks.native_tests.ops_higher_common import tensor, op1, op2, scale, total, values, same_words
from checks.native_tests.core_ops_common import dims2
from sequence.exec import HostExec
from sequence.exec_device import DeviceExec
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, CPU_COLUMN_BUILD, check_cases_serial, require


comptime STEP_PLACEMENT_CASES = 2
#: the fit's step carries its memory plan
comptime _PLACED = is_defined["MOJOLEARN_GRAPH_STEP_PLACEMENT"]()

comptime _MUL = 4
comptime _RELU = 6


def _same_ints(got: List[Int], want: List[Int], what: String) raises:
    require(len(got) == len(want), what + ": " + String(len(got)) + " entries, expected " + String(len(want)))
    for i in range(len(want)):
        require(got[i] == want[i], what + ": entry " + String(i) + " is " + String(got[i]) + ", expected "
                + String(want[i]))


def run_step_placement_case[E: Exec & Movable & Deinitable](mut s: OpsSession[E], which: Int, planned: Bool) raises -> Int:
    """One fit of case `which`; with `planned` False the kept memory plan is taken out before the fit. Checks the plan
    and the weights by hand; answers how many slots the training tape took."""
    require(which >= 0 and which < STEP_PLACEMENT_CASES, "unknown step placement case")
    var label = "step placement case " + String(which)
    var data: List[Float32] = [1.0, -2.0]
    var rate = Float32(0.5)
    var parameters = List[Int]()
    var after = List[List[Float32]]()
    var want_at = List[Int]()
    var want_dies = List[Int]()
    var x: Int
    var y: Int
    if which == 0:
        x = tensor(s, data, dims2(1, 2))
        var a1: List[Float32] = [2.0, 3.0]
        var a2: List[Float32] = [0.5, 1.0]
        var a3: List[Float32] = [4.0, 1.0]
        var w1 = tensor(s, a1, dims2(1, 2))
        var w2 = tensor(s, a2, dims2(1, 2))
        var w3 = tensor(s, a3, dims2(1, 2))
        var h1 = op1(s, _RELU, op2(s, _MUL, x, w1))
        var h2 = op1(s, _RELU, op2(s, _MUL, h1, w2))
        var h3 = op1(s, _RELU, op2(s, _MUL, h2, w3))
        y = total(s, h3)
        parameters.append(w1)
        parameters.append(w2)
        parameters.append(w3)
        var b1: List[Float32] = [1.0, 3.0]
        var b2: List[Float32] = [-3.5, 1.0]
        var b3: List[Float32] = [3.5, 1.0]
        after.append(b1^)
        after.append(b2^)
        after.append(b3^)
        var at0: List[Int] = [0, 0, 1, 1, 2, 2, 3, 3]
        var dies0: List[Int] = [0, 2, 4]
        want_at = at0^
        want_dies = dies0^
    else:
        data[1] = 2.0
        rate = Float32(0.25)
        x = tensor(s, data, dims2(1, 2))
        var a1: List[Float32] = [3.0, 1.0]
        var a2: List[Float32] = [2.0, 5.0]
        var w = tensor(s, a1, dims2(1, 2))
        var v = tensor(s, a2, dims2(1, 2))
        var h = op1(s, _RELU, op2(s, _MUL, x, w))
        y = total(s, op2(s, _MUL, scale(s, h, 2.0), v))
        parameters.append(w)
        parameters.append(v)
        var b1: List[Float32] = [2.0, -4.0]
        var b2: List[Float32] = [0.5, 4.0]
        after.append(b1^)
        after.append(b2^)
        var at1: List[Int] = [0, 0, 1, 1, 1, 1]
        var dies1: List[Int] = [0]
        want_at = at1^
        want_dies = dies1^
    var ins: List[Int] = [x]
    var outs: List[Int] = [y]
    var pid = s.capture(ins, outs)
    var p = s.program(pid)
    # THE PLAN, in every build: every parameter of these programs is trained
    var trainable = List[Bool](length=len(p.params), fill=True)
    var plan = program_step_placement(p, trainable)
    _same_ints(plan.dies_at, want_at, label + ": the plan's starts by node")
    _same_ints(plan.dies, want_dies, label + ": the nodes whose value is handed back")
    # THE FIT, as Program.fit's entry makes it: the step's description and plan looked for, then the fit
    var opt = s.optimizer(OpsOptimizerRequest(0, False, 0, 1, rate, Float32(0.0), Float32(0.9), Float32(0.999),
                                              Float32(1e-8), Float32(0.0), Float32(0.1), Float32(0.0)))
    var srcs = List[CastIn]()
    srcs.append(CastIn.f32_c(Int(data.unsafe_ptr()), 1, 2))
    var shapes = List[ShapeN]()
    shapes.append(ShapeN.of(dims2(1, 2)))
    var curve = List[Float32](length=1, fill=Float32(0))
    keep_training(s, pid, parameters)
    var pi = s._program_index(pid)
    if not planned and len(s.program_replays[pi]) > 0:
        s.program_replays[pi][0].step_plan.clear()
    _ = train_program_control(s, pid, srcs, shapes, CastIn.f32_c(0, 1, 1), 0, Float32(1.0), opt, parameters, 1, 1, False,
                              UInt64(0), FP(unsafe_from_address=Int(curve.unsafe_ptr())), 0, 0)
    _ = len(data)
    _ = len(curve)
    for j in range(len(parameters)):
        same_words(values(s, parameters[j], dims2(1, 2)), after[j], label + ": parameter " + String(j)
                   + " after the step" + (" (with the plan)" if planned else " (without the plan)"))
    return len(s.prog_tape._buffers)


def _compare(which: Int, with_plan: Int, without: Int) raises:
    var saved = (3 if which == 0 else 1) if _PLACED else 0
    require(with_plan == without - saved, "step placement case " + String(which) + ": the fit with the plan took "
            + String(with_plan) + " slots, the fit without it " + String(without) + ", expected " + String(saved)
            + " fewer" + (" (built with the plan's define)" if _PLACED else " (built without the plan's define)"))


# The host column: the cases across host cores, each on two host sessions of its own, one after the other (the fit with
# the plan, then the fit without it). The device column: DeviceExec shares sequence_ctx() and its pool, so the cases run
# one after another (as autograd_chain_fusion's).
def test_step_placement() raises:
    comptime if CPU_COLUMN_BUILD:
        def host_case(which: Int) raises:
            var slots = List[Int]()
            for arm in range(2):
                var s = OpsSession[HostExec](HostExec(), False)
                try:
                    slots.append(run_step_placement_case(s, which, arm == 0))
                except error:
                    s.close()
                    raise error
                s.close()
            _compare(which, slots[0], slots[1])
        check_cases("step_placement", STEP_PLACEMENT_CASES, host_case)
    else:
        def device_case(which: Int) raises:
            var slots = List[Int]()
            for arm in range(2):
                var s = OpsSession[DeviceExec](DeviceExec(), False)
                try:
                    slots.append(run_step_placement_case(s, which, arm == 0))
                except error:
                    s.close()
                    raise error
                s.close()
            _compare(which, slots[0], slots[1])
        check_cases_serial("step_placement", STEP_PLACEMENT_CASES, device_case)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
