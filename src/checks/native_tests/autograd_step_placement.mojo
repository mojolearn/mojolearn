# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The memory plan of a training step (lane w1200; autograd/program_step_record.mojo; the design and the proofs:
~/mojolearn-evidence/w1200/step_record.md, proofs.md).

The plan is the default since lane w1223's judgment (autograd/program_step_record.mojo GRAPH_STEP_PLACEMENT); -D
MOJOLEARN_GRAPH_STEP_PLACEMENT_OFF=1 ends it ("the plan's define" below reads "a build with the plan"). The check holds
in BOTH builds:

  every build     THE PLAN, BY HAND (autograd/program_optimize.mojo `program_step_placement` is a function of the
                  description and the trained set in every build): which node's value is handed back after which node;
                  THE WEIGHTS after one step, by hand, exact in float32 (where a value lies changes no word)
  with the define a fit that carries the plan takes exactly `saved` fewer slots of the training tape than the same fit
                  with the plan taken out of the kept owner (the same build, a second session): each value handed back
                  is the next slot taken, and (lane w1200b) the gradient buffers of the values that are no output are
                  taken by the backward and handed back after their own backward (autograd/tape.mojo
                  STEP_LAZY_GRADIENTS), so the backward holds the two of its frontier
  without it      the two fits take the same number of slots

THE SLOTS, BY HAND (a slot is taken where the tape's cursor passes its last slot; after the backward the fit records
scale(loss), a value and a gradient buffer, at the cursor the forward left):
  case 0 without the plan: 3 trained leaves' gradients, 6 nodes of a value and a gradient buffer each, the sum's value,
     partials and gradient, no backward scratch (every gradient has one contribution), then 2: 3 + 12 + 3 + 2 = 20.
     With it: 3 leaves; the forward holds h1, h2, h3 and one product at a time (the next product takes the slot the
     last one gave back), 4 slots at its peak, and hands the last product's back: 6 in use, 7 made; the sum takes 3
     (the first of them is the slot handed back): 9 in use, 9 made. The backward takes 2 more (h3's gradient, then
     m3's while h3's is still read; from then on each first contribution takes the slot the node before the last gave
     back): 11. scale(loss) takes two of the slots the backward used. 11: 9 fewer.
  case 1 without: 2 + 8 + 3 + 2 = 15. With: 2 leaves, m, h (m handed back: 3 in use, 4 made), a, b (5 in use, 5 made),
     the sum's 3: 8. The backward takes 2 more (b's, then a's while b's is read; h's and m's reuse them): 10. 5 fewer.
  case 2 (the tape alone, no fit; `run_lazy_gradient_case`): m = x w, h = relu(m), d = 2 h, c = d + w, y = sum(c) at
     x = (1, 2) (no gradient), w = (3, -1). Forward: m = (3, -2), h = (3, 0), d = (6, 0), c = (9, -1), y = 8.
     Backward: dc = (1, 1); d BORROWS c's buffer (a same-shape add's once-read operand); w's first term (1, 1) from c;
     dh = 2 dd = (2, 2); dm = (2, 0); w's second term x dm = (2, 0), added from scratch: dw = (3, 1), in both forms and
     after a second backward on the same graph. Slots: with m, h, d, c recorded for the backward to take their
     gradient buffers, the forward takes 4 fewer and the backward 2 more (c's, held while d, which borrowed it, is
     read; h's; m's takes c's once d's backward let it go): 2 fewer with the define, none without (the tape ignores
     the word then). With the define the gradient of h is not kept (`gradient` refuses); without, it is.
     Then (lane w1251, `_lazy_root`) the ROOT itself recorded so: z = sum(2 w), dw = (2, 2) by hand, in both forms: the
     scalar backward answers such a root (it refused it in words before that lane).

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
from autograd.tape import Tape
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
#: the fits' cases, then the tape's own (case 2)
comptime STEP_PLACEMENT_ALL = 3
#: the fit's step carries its memory plan
comptime _PLACED = not is_defined["MOJOLEARN_GRAPH_STEP_PLACEMENT_OFF"]()  # (lane w1223: the plan is the default)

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
    var saved = (9 if which == 0 else 5) if _PLACED else 0  # (the module note, THE SLOTS, BY HAND)
    require(with_plan == without - saved, "step placement case " + String(which) + ": the fit with the plan took "
            + String(with_plan) + " slots, the fit without it " + String(without) + ", expected " + String(saved)
            + " fewer" + (" (built with the plan's define)" if _PLACED else " (built without the plan's define)"))


def run_lazy_gradient_case[E: Exec & Movable & Deinitable](mut s: OpsSession[E], lazy: Bool) raises -> Int:
    """Case 2 of the module note on a tape of its own (the session lends its executor): the graph recorded with the
    intermediates' gradient buffers left to the backward (`lazy`) or taken as recorded. The leaf's gradient by hand
    after each of two backwards; whether an intermediate's gradient is kept; answers the slots the tape took."""
    var label = "step placement case 2 (" + ("gradient buffers taken by the backward" if lazy else "as recorded") + ")"
    var tape = Tape()
    var xs: List[Float32] = [1.0, 2.0]
    var ws: List[Float32] = [3.0, -1.0]
    var want: List[Float32] = [3.0, 1.0]
    var slots = 0
    try:
        var x = tape.tensor(s.ex, xs, 1, 2, False)
        var w = tape.tensor(s.ex, ws, 1, 2, True)
        tape.record_lazily(lazy)
        var m = tape.multiply(s.ex, x, w)
        var h = tape.relu(s.ex, m)
        var d = tape.scale(s.ex, h, Float32(2.0))
        var c = tape.add(s.ex, d, w)
        tape.record_lazily(False)
        var y = tape.sum(s.ex, c)
        for again in range(2):
            tape.backward(s.ex, y)
            same_words(tape.gradients(s.ex, w), want, label + ": the leaf's gradient after backward " + String(again))
        var kept = True
        try:
            _ = tape.gradient(h)
        except:
            kept = False
        require(kept == (not (lazy and _PLACED)), label + ": an intermediate's gradient is "
                + ("kept" if kept else "not kept"))
        slots = len(tape._buffers)
    except error:
        tape.release(s.ex)
        raise error
    tape.release(s.ex)
    _lazy_root(s, lazy)
    return slots


def _lazy_root[E: Exec & Movable & Deinitable](mut s: OpsSession[E], lazy: Bool) raises:
    """Lane w1251, THE ROOT ITSELF recorded for the backward to take its gradient buffer (a tape of its own, after case
    2's slots were counted): d = 2 w, z = sum(d) at w = (3, -1), both recorded while the word is set. BY HAND: z = 4;
    dz = 1, dd = (1, 1), dw = 2 dd = (2, 2). Before that lane the scalar backward refused such a root in words ("the
    backward's root was recorded without gradient storage"): now its seed is a word of the call's own and the walk
    takes the root's buffer as it takes every such node's."""
    var label = "step placement case 2 (the root " + ("left to the backward" if lazy else "as recorded") + ")"
    var tape = Tape()
    var ws: List[Float32] = [3.0, -1.0]
    var want: List[Float32] = [2.0, 2.0]
    try:
        var w = tape.tensor(s.ex, ws, 1, 2, True)
        tape.record_lazily(lazy)
        var d = tape.scale(s.ex, w, Float32(2.0))
        var z = tape.sum(s.ex, d)
        tape.record_lazily(False)
        tape.backward(s.ex, z)
        same_words(tape.gradients(s.ex, w), want, label + ": the leaf's gradient")
    except error:
        tape.release(s.ex)
        raise error
    tape.release(s.ex)


def _lazy_compare(taken: Int, recorded: Int) raises:
    var saved = 2 if _PLACED else 0  # (the module note, case 2)
    require(taken == recorded - saved, "step placement case 2: the tape took " + String(taken)
            + " slots with the gradient buffers left to the backward and " + String(recorded) + " as recorded, expected "
            + String(saved) + " fewer")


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
                    if which < STEP_PLACEMENT_CASES:
                        slots.append(run_step_placement_case(s, which, arm == 0))
                    else:
                        slots.append(run_lazy_gradient_case(s, arm == 0))
                except error:
                    s.close()
                    raise error
                s.close()
            if which < STEP_PLACEMENT_CASES:
                _compare(which, slots[0], slots[1])
            else:
                _lazy_compare(slots[0], slots[1])
        check_cases("step_placement", STEP_PLACEMENT_ALL, host_case)
    else:
        def device_case(which: Int) raises:
            var slots = List[Int]()
            for arm in range(2):
                var s = OpsSession[DeviceExec](DeviceExec(), False)
                try:
                    if which < STEP_PLACEMENT_CASES:
                        slots.append(run_step_placement_case(s, which, arm == 0))
                    else:
                        slots.append(run_lazy_gradient_case(s, arm == 0))
                except error:
                    s.close()
                    raise error
                s.close()
            if which < STEP_PLACEMENT_CASES:
                _compare(which, slots[0], slots[1])
            else:
                _lazy_compare(slots[0], slots[1])
        check_cases_serial("step_placement", STEP_PLACEMENT_ALL, device_case)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
