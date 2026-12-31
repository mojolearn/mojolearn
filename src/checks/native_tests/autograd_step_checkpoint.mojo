# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Automatic activation checkpointing in a fit's step (lane w1200b; autograd/program_optimize.mojo
`checkpoint_segments`, autograd/program_checkpoint.mojo; the design: ~/mojolearn-evidence/w1200/checkpointing.md).

The pass is compiled by default since lane w1223's judgment (autograd/program_step_record.mojo GRAPH_STEP_CHECKPOINT;
-D MOJOLEARN_GRAPH_STEP_CHECKPOINT_OFF=1 takes it out) and runs for a fit that ASKS: Program.fit(recompute_every=), the
`recompute_every` of `keep_training` here (0: the count rule; k: the caller's stride). The check holds in BOTH builds:

  every build      THE SEGMENTS, BY HAND (`checkpoint_segments` is a function of the description and the trained set in
                   every build), and THE DESCRIPTION the rewrite leaves (`checkpoint_description`): its operations, each
                   checkpoint node's operand count and its planner's mark;
                   THE WEIGHTS after one step of plain SGD, by hand, exact in float32 (a checkpointed step is the plain
                   step bit for bit: autograd/nn_ckpt.mojo, BITS)
  with the define  the fit's kept description is the rewritten one (the step ran through the checkpoint nodes)
  without it       no description is kept for the checkpoint's sake

The cases (one row; x = (1, -2); nine weights w0 .. w8 = (1, 1), all trained; the program's own scalar output is the loss):
  0  a chain: m_i = h_(i-1) w_i (elementwise), h_i = relu(m_i), i = 0 .. 8 (h_(-1) = x); y = sum(h_8).
     Nodes 0 .. 17 (m_i is node 2 i, h_i node 2 i + 1), node 18 the sum, an output (no member). A run of 18: the stride
     is the least k with k k >= 18: 5. Every value is read by the next node alone, so every cut is admitted:
     [0, 5) [5, 10) [10, 15) [15, 18). The description: four checkpoint nodes and the sum. Operands (the entering value,
     then the weights the segment's products read): m0 h0 m1 h1 m2: x, w0, w1, w2 = 4; h2 m3 h3 m4 h4: m2, w3, w4 = 3;
     m5 h5 m6 h6 m7: h4, w5, w6, w7 = 4; h7 m8 h8: m7, w8 = 2.
     The step: m_0 = (1, -2), every h_i = (1, 0), y = 1. dy/dw_i = (1, 0) for every i (the first component is the
     product of the other weights' first components, 1; the second is cut by the first relu). Rate 0.5: every
     w_i = (0.5, 1).
  1  the same chain with a value read far away: y = sum(h_8 + h_1). Node 18 is the addition (a member), node 19 the sum.
     A run of 19, stride 5. h_1 (node 3) is read by node 4 and by node 18: no segment that makes it inside may end before
     node 18, which is past twice the stride from any start at or before node 3, so nodes 0 .. 3 stay as they are and
     the first segment starts at node 4, where h_1 is an operand like any other: [4, 9) [9, 14) [14, 19).
     The step: y = 2. dy/dw_i = (1, 0) through h_8 for every i, and (1, 0) more through h_1 for w_0 and w_1. Rate 0.25:
     w_0 = w_1 = (0.5, 1), the others (0.75, 1).
  2  (lane w1223) case 0's chain with THE CALLER'S STRIDE, 3: a run of 18 cut every 3 nodes, every cut admitted:
     [0, 3) [3, 6) [6, 9) [9, 12) [12, 15) [15, 18). The description: six checkpoint nodes and the sum. Operands:
     m0 h0 m1: x, w0, w1 = 3; h1 m2 h2: m1, w2 = 2; m3 h3 m4: h2, w3, w4 = 3; h4 m5 h5: m4, w5 = 2; m6 h6 m7: h5, w6, w7 = 3;
     h7 m8 h8: m7, w8 = 2. The step is case 0's: every w_i = (0.5, 1) (the weights are the same for every stride).
  3  (lane w1223) case 0's chain with a stride of the run's length, 18: NO segment (every activation is kept), and none
     with the stride 1 either; the description is the captured one (nine products, nine relus, the sum) and nothing is
     kept for the checkpoint's sake. The step is case 0's.
"""
from std.sys.compile import is_defined
from autograd.ops_api import OpsSession
from autograd.optimizer_requests import OpsOptimizerRequest
from autograd.program_inference_metadata import ProgramOptimization
from autograd.program_kept import keep_training
from autograd.program_optimize import checkpoint_segments
from autograd.program_checkpoint import checkpoint_description
from autograd.program_runtime import train_program_control
from autograd.rankn import ShapeN
from core.cast_in import CastIn
from sequence.exec_trait import Exec
from sequence.ops import FP
from checks.native_tests.ops_higher_common import tensor, op1, op2, total, values, same_words
from checks.native_tests.core_ops_common import dims2
from sequence.exec import HostExec
from sequence.exec_device import DeviceExec
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, CPU_COLUMN_BUILD, check_cases_serial, require


comptime STEP_CHECKPOINT_CASES = 4
#: the fit's step recomputes its segments where the fit asks (lane w1223: the product's own switch, one statement of it;
#: the file read the define itself while the pass was an experiment)
comptime _CHECKPOINTED = not is_defined["MOJOLEARN_GRAPH_STEP_CHECKPOINT_OFF"]()

comptime _ADD = 2
comptime _MUL = 4
comptime _RELU = 6
comptime _SUM = 15
comptime _CHECKPOINT = 119


def _same_ints(got: List[Int], want: List[Int], what: String) raises:
    require(len(got) == len(want), what + ": " + String(len(got)) + " entries, expected " + String(len(want)))
    for i in range(len(want)):
        require(got[i] == want[i], what + ": entry " + String(i) + " is " + String(got[i]) + ", expected "
                + String(want[i]))


def run_step_checkpoint_case[E: Exec & Movable & Deinitable](mut s: OpsSession[E], which: Int) raises:
    """One case of the module note: the segments and the description by hand, then one fit and the weights by hand."""
    require(which >= 0 and which < STEP_CHECKPOINT_CASES, "unknown step checkpoint case")
    var label = "step checkpoint case " + String(which)
    var data: List[Float32] = [1.0, -2.0]
    var ones: List[Float32] = [1.0, 1.0]
    var x = tensor(s, data, dims2(1, 2))
    var parameters = List[Int]()
    var h = x
    var early = x
    for i in range(9):
        var w = tensor(s, ones, dims2(1, 2))
        parameters.append(w)
        h = op1(s, _RELU, op2(s, _MUL, h, w))
        if i == 1:
            early = h
    var y = total(s, h)
    var want_segments: List[Int] = [0, 5, 5, 10, 10, 15, 15, 18]
    var want_codes: List[Int] = [_CHECKPOINT, _CHECKPOINT, _CHECKPOINT, _CHECKPOINT, _SUM]
    var want_operands: List[Int] = [4, 3, 4, 2, 1]
    var rate = Float32(0.5)
    var stride = 0  # (the count rule; cases 2 and 3: the caller's)
    if which == 2:
        var segments2: List[Int] = [0, 3, 3, 6, 6, 9, 9, 12, 12, 15, 15, 18]
        var codes2: List[Int] = [_CHECKPOINT, _CHECKPOINT, _CHECKPOINT, _CHECKPOINT, _CHECKPOINT, _CHECKPOINT, _SUM]
        var operands2: List[Int] = [3, 2, 3, 2, 3, 2, 1]
        want_segments = segments2^
        want_codes = codes2^
        want_operands = operands2^
        stride = 3
    if which == 3:
        var codes3: List[Int] = [_MUL, _RELU, _MUL, _RELU, _MUL, _RELU, _MUL, _RELU, _MUL, _RELU, _MUL, _RELU, _MUL,
                                 _RELU, _MUL, _RELU, _MUL, _RELU, _SUM]
        var operands3: List[Int] = [2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 1]
        want_segments = List[Int]()
        want_codes = codes3^
        want_operands = operands3^
        stride = 18
    if which == 1:
        y = total(s, op2(s, _ADD, h, early))
        var segments1: List[Int] = [4, 9, 9, 14, 14, 19]
        # nodes 0 .. 3 as they were (m0 h0 m1 h1); nodes 4 .. 8, m2 h2 m3 h3 m4: h1, w2, w3, w4 = 4 operands;
        # nodes 9 .. 13, h4 m5 h5 m6 h6: m4, w5, w6 = 3; nodes 14 .. 18, m7 h7 m8 h8 and the addition: h6, h1, w7, w8 = 4;
        # then the sum
        var codes1: List[Int] = [_MUL, _RELU, _MUL, _RELU, _CHECKPOINT, _CHECKPOINT, _CHECKPOINT, _SUM]
        var operands1: List[Int] = [2, 1, 2, 1, 4, 3, 4, 1]
        want_segments = segments1^
        want_codes = codes1^
        want_operands = operands1^
        rate = Float32(0.25)
    var ins: List[Int] = [x]
    var outs: List[Int] = [y]
    var pid = s.capture(ins, outs)
    var p = s.program(pid)
    # THE SEGMENTS AND THE DESCRIPTION, in every build
    var trainable = List[Bool](length=len(p.params), fill=True)
    _same_ints(checkpoint_segments(p, trainable, stride), want_segments, label + ": the segments [first, stop)")
    if which == 3:
        # a stride of 1 keeps every activation too, and so does any stride past the run's length
        require(len(checkpoint_segments(p, trainable, 1)) == 0, label + ": a stride of 1 made a segment")
        require(len(checkpoint_segments(p, trainable, 1000)) == 0, label + ": a stride past the run's length made a segment")
    var plan = ProgramOptimization(p)
    checkpoint_description(plan, trainable, stride)
    var codes = List[Int]()
    var operands = List[Int]()
    for k in range(plan.program.n_nodes()):
        codes.append(plan.program.code[k])
        operands.append(plan.program.a_at[k + 1] - plan.program.a_at[k])
        if plan.program.code[k] == _CHECKPOINT:
            require(plan.program.ints[plan.program.i_at[k] + 5] == 2, label + ": node " + String(k)
                    + " does not carry the planner's mark in its recompute word")
    _same_ints(codes, want_codes, label + ": the description's operations")
    _same_ints(operands, want_operands, label + ": the description's operand counts")
    # THE FIT, as Program.fit's entry makes it
    var opt = s.optimizer(OpsOptimizerRequest(0, False, 0, 1, rate, Float32(0.0), Float32(0.9), Float32(0.999),
                                              Float32(1e-8), Float32(0.0), Float32(0.1), Float32(0.0)))
    var srcs = List[CastIn]()
    srcs.append(CastIn.f32_c(Int(data.unsafe_ptr()), 1, 2))
    var shapes = List[ShapeN]()
    shapes.append(ShapeN.of(dims2(1, 2)))
    var curve = List[Float32](length=1, fill=Float32(0))
    # (lane w1223: the fit ASKS, as Program.fit(recompute_every=stride) does; a library built without the mechanism
    # refuses the word, so there the fit is the plain one)
    comptime if _CHECKPOINTED:
        keep_training(s, pid, parameters, stride)
    else:
        keep_training(s, pid, parameters)
    _ = train_program_control(s, pid, srcs, shapes, CastIn.f32_c(0, 1, 1), 0, Float32(1.0), opt, parameters, 1, 1, False,
                              UInt64(0), FP(unsafe_from_address=Int(curve.unsafe_ptr())), 0, 0)
    _ = len(data)
    _ = len(curve)
    var half: List[Float32] = [0.5, 1.0]
    var three_quarters: List[Float32] = [0.75, 1.0]
    for j in range(len(parameters)):
        if which == 0 or j < 2:
            same_words(values(s, parameters[j], dims2(1, 2)), half, label + ": weight " + String(j) + " after the step")
        else:
            same_words(values(s, parameters[j], dims2(1, 2)), three_quarters,
                       label + ": weight " + String(j) + " after the step")
    var pi = s._program_index(pid)
    var kept = 0
    if len(s.program_replays[pi]) > 0 and len(s.program_replays[pi][0].trained) > 0:
        kept = s.program_replays[pi][0].trained[0].program.n_nodes()
    # (case 3 rewrites nothing: no pass of the default build fits a chain of products and relus on a gradient's way, so
    # no description is kept at all)
    var want_kept = len(want_codes) if _CHECKPOINTED and which != 3 else 0
    require(kept == want_kept, label + ": the fit's kept description holds " + String(kept) + " operations, expected "
            + String(want_kept) + (" (the checkpoint is compiled in)" if _CHECKPOINTED else " (built without it)"))


# The host column: the cases across host cores, each on a host session of its own. The device column: DeviceExec shares
# sequence_ctx() and its pool, so the cases run one after another (as autograd_step_placement's).
def test_step_checkpoint() raises:
    comptime if CPU_COLUMN_BUILD:
        def host_case(which: Int) raises:
            var s = OpsSession[HostExec](HostExec(), False)
            try:
                run_step_checkpoint_case(s, which)
            except error:
                s.close()
                raise error
            s.close()
        check_cases("step_checkpoint", STEP_CHECKPOINT_CASES, host_case)
    else:
        def device_case(which: Int) raises:
            var s = OpsSession[DeviceExec](DeviceExec(), False)
            try:
                run_step_checkpoint_case(s, which)
            except error:
                s.close()
                raise error
            s.close()
        check_cases_serial("step_checkpoint", STEP_CHECKPOINT_CASES, device_case)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
